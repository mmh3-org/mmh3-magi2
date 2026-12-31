use super::{
    Array, Context, Dtype, MPP_HEADER, MetalKernel, MetalKernelApplyOptions, MetalKernelOptions,
    MetalKernelOutput, Result, TemplateArg, ensure, expand_levels,
};
use crate::engine::{
    int4::{ExpertCodebook, RawInt4, RawSlot},
    io_plan::{CONVROT_BUCKET, convrot_rows},
};
use mlx_rs::ops::indexing::IndexOp;

pub(crate) enum ExpertProjection {
    Gate,
    RotatedGate,
    Down,
}

fn codes(
    bank: &RawInt4,
    book: Option<ExpertCodebook<'_>>,
    count: i32,
    n: i32,
    k: i32,
) -> Result<Array> {
    ensure!(
        bank.codes.ndim() == 3
            && (1..=bank.codes.shape()[0]).contains(&count)
            && bank.codes.shape()[1..] == [n, k / 8]
            && bank.scales.shape() == &bank.codes.shape()[..2]
            && bank.codes.dtype() == Dtype::Uint32
            && bank.scales.dtype() == Dtype::Float32,
        "invalid MAGI-2 expert weight layout"
    );
    let Some(book) = book else {
        return Ok(bank.codes.clone());
    };
    // The last window may use a larger slot. Only live experts have validated relative scales.
    ensure!(i32::try_from(book.experts)? == count);
    expand_levels(
        &bank.codes,
        &bank.scales,
        book.relative,
        book.table,
        &[count, n, k],
        true,
    )
}

pub(crate) struct ExpertWindow<'a> {
    up: Array,
    up_scale: &'a Array,
    down: Array,
    down_scale: &'a Array,
    codebook: bool,
}

impl<'a> ExpertWindow<'a> {
    pub(crate) fn new(
        slot: &'a RawSlot,
        tables: Option<&[Array; 2]>,
        experts: usize,
    ) -> Result<Self> {
        Self::from_banks(
            (&slot.up, slot.codebook(tables, experts, true)?),
            (&slot.dn, slot.codebook(tables, experts, false)?),
            experts,
        )
    }

    pub(super) fn from_banks(
        (up, up_book): (&'a RawInt4, Option<ExpertCodebook<'_>>),
        (down, down_book): (&'a RawInt4, Option<ExpertCodebook<'_>>),
        experts: usize,
    ) -> Result<Self> {
        let count = i32::try_from(experts)?;
        let codebook = up_book.is_some();
        ensure!((1..=256).contains(&count) && down_book.is_some() == codebook);
        Ok(Self {
            up: codes(up, up_book, count, 4096, 512)?,
            up_scale: &up.scales,
            down: codes(down, down_book, count, 512, 2048)?,
            down_scale: &down.scales,
            codebook,
        })
    }

    pub(crate) fn project_padded(
        &self,
        input: &Array,
        tiles: &Array,
        tokens: &Array,
        projection: ExpertProjection,
    ) -> Result<Array> {
        thread_local! {
            static EXPERT: MetalKernel = MetalKernel::new(
                "magi2_convrot_lookup",
                &["a", "wu", "su", "wd", "sd", "tiles", "tokens", "lut"],
                &["out"],
                BODY,
                MetalKernelOptions {
                    header: [MPP_HEADER, super::WEIGHT_PAIR, HEADER, TABLE_ACTIVATION].concat(),
                    ensure_row_contiguous: true,
                    atomic_outputs: false,
                },
            ).expect("MAGI-2 expert kernel");
            static FACTORS: Result<Array> = swiglu_factors();
        }
        let rows = i32::try_from(tokens.size())?;
        ensure!(
            rows > 0
                && input.ndim() == 2
                && input.shape()[0] > 0
                && input.shape()[1] == 512
                && input.dtype() == Dtype::Bfloat16
                && tiles.ndim() == 2
                && tiles.shape()[1] == 3
                && tiles.shape()[0] > 0
                && tiles.dtype() == Dtype::Uint32
                && tokens.ndim() == 1
                && tokens.dtype() == Dtype::Uint32,
            "invalid MAGI-2 expert tile layout"
        );
        let padded = convrot_rows(rows);
        let grid = tiles.shape()[0]
            .checked_add(i32::from(padded > rows))
            .context("too many ConvRot tiles")?;
        let down = matches!(projection, ExpertProjection::Down);
        let lut = FACTORS.with(|lut| {
            lut.as_ref()
                .cloned()
                .map_err(|err| anyhow::anyhow!("generating expert activation table: {err:#}"))
        })?;
        let mut out = EXPERT.with(|kernel| unsafe {
            kernel.apply(
                &[
                    input,
                    &self.up,
                    self.up_scale,
                    &self.down,
                    self.down_scale,
                    tiles,
                    tokens,
                    &lut,
                ],
                &[MetalKernelOutput {
                    shape: vec![padded, if down { 512 } else { 2048 }],
                    dtype: Dtype::Bfloat16,
                }],
                (512, grid, 1),
                (512, 1, 1),
                MetalKernelApplyOptions {
                    template_args: vec![
                        (
                            "GATE".into(),
                            TemplateArg::Bool(matches!(projection, ExpertProjection::Gate)),
                        ),
                        (
                            "ROTATED".into(),
                            TemplateArg::Bool(matches!(projection, ExpertProjection::RotatedGate)),
                        ),
                        ("BUCKET".into(), TemplateArg::Int(CONVROT_BUCKET)),
                        ("CODEBOOK".into(), TemplateArg::Bool(self.codebook)),
                    ],
                    ..Default::default()
                },
            )
        })?;
        out.pop().context("missing expert output")
    }

    pub(crate) fn forward(&self, input: &Array, tiles: &Array, tokens: &Array) -> Result<Array> {
        let out = self.project_padded(input, tiles, tokens, ExpertProjection::Down)?;
        let rows = tokens.shape()[0];
        Ok(if out.shape()[0] == rows {
            out
        } else {
            out.index(..rows)
        })
    }
}

pub(super) fn swiglu_factors() -> Result<Array> {
    let words = Array::from_slice(&(0..=u16::MAX).collect::<Vec<_>>(), &[65536]);
    let generate = MetalKernel::new(
        "magi2_swiglu_factors",
        &["words"],
        &["lut"],
        r#"
    const uint i = thread_position_in_grid.x;
    const float g = min(float(as_type<bfloat>(words[i])), 7.0f);
    volatile float x = g * 1.702f;
    const float t = 1.0f / (1.0f + metal::exp(metal::abs(x)));
    lut[i] = g * (g < 0 ? t : 1.0f - t);
"#,
        MetalKernelOptions {
            header: String::new(),
            ensure_row_contiguous: true,
            atomic_outputs: false,
        },
    )?;
    let out = unsafe {
        generate.apply(
            &[&words],
            &[MetalKernelOutput {
                shape: vec![65536],
                dtype: Dtype::Float32,
            }],
            (65536, 1, 1),
            (256, 1, 1),
            MetalKernelApplyOptions::default(),
        )
    }?;
    let values = out.into_iter().next().context("missing table")?;
    values.eval()?;
    Ok(values)
}

pub(super) const TABLE_ACTIVATION: &str = r#"
inline vec<bfloat, 8> table_activation(const thread vec<float, 8> (&acc)[2], const device float* lut) {
    vec<float, 8> z;
    _Pragma("clang loop unroll(full)") for (ushort j = 0; j < 8; ++j)
        z[j] = lut[as_type<ushort>(bfloat(acc[0][j]))];
    vec<bfloat, 8> up;
    _Pragma("clang loop unroll(full)") for (ushort j = 0; j < 8; ++j) {
        const float u = clamp(float(bfloat(acc[1][j])), -7.0f, 7.0f);
        up[j] = bfloat(z[j] * (u + 1.0f));
    }
    return up;
}
"#;

pub(super) const HEADER: &str = r#"
using RotationSigns = metal::array<vec<bfloat, 8>, 32>;
constexpr RotationSigns make_rotation_signs() {
    RotationSigns signs{};
    for (ushort lane = 0; lane < 32; ++lane) {
        const short2 at = frag_coord(lane);
        for (ushort j = 0; j < 8; ++j) {
            const ushort bits = (at.y + 8 * (j / 4)) ^ (at.x + j % 4);
            const bool neg = ((bits & 3) == 3) != ((bits & 12) == 12);
            signs[lane][j] = bfloat(neg ? -0.0625f : 0.0625f);
        }
    }
    return signs;
}

constant constexpr RotationSigns rotation_signs = make_rotation_signs();

inline bool flip_fragment(uint k, uint col) {
    const uint mask = k ^ col;
    return (mask & 48) == 48;
}

inline uint fragment_index(uint col, uint page, uint lane, uint pages) {
    return (col * pages + page) * 32 + lane;
}

inline void rotate_pair(const threadgroup uint4* input, thread vec<float, 8> (&acc)[2],
                         uint page, uint col, uint lane, uint pages) {
    const auto base = rotation_signs[lane];

    // For col below 128 the signs of the four panels are +++- and ++-+.
    // For the upper pair they are +-++ and -+++. Keep the tap order within each panel.
    acc[0] = vec<float, 8>(0);
    constexpr auto desc = matmul2d_descriptor(
        16, 16, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    _Pragma("clang loop unroll(full)") for (ushort k = 0; k < 128; k += 32) {
        if (k == 64 && col >= 128) acc[0] = -acc[0];
        auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
        auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
        auto sum = op.template get_destination_cooperative_tensor<
            remove_addrspace_t<decltype(left)>, remove_addrspace_t<decltype(right)>, float>();
        _Pragma("clang loop unroll(full)") for (ushort i = 0; i < 2; ++i) {
            const ushort d = k + 16 * i;
            const auto f = as_type<vec<bfloat, 8>>(input[fragment_index(d / 16, page, lane, pages)]);
            _Pragma("clang loop unroll(full)") for (ushort j = 0; j < 8; ++j) left[8 * i + j] = f[j];
            const bool neg = flip_fragment(d, col);
            _Pragma("clang loop unroll(full)") for (ushort j = 0; j < 8; ++j)
                right[8 * i + j] = neg ? -base[j] : base[j];
        }
        _Pragma("clang loop unroll(full)") for (ushort j = 0; j < 8; ++j) sum[j] = acc[0][j];
        op.run(left, right, sum);
        _Pragma("clang loop unroll(full)") for (ushort j = 0; j < 8; ++j) acc[0][j] = sum[j];
    }
    if (col >= 128) acc[0] = -acc[0];
    acc[1] = -acc[0];

    // The two columns now take the same right fragment. Move the sign change to
    // the running sums at the last panel boundary, before the final rounding.
    constexpr auto suffix = matmul2d_descriptor(
        16, 32, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<suffix, execution_simdgroup> pair;
    _Pragma("clang loop unroll(full)") for (ushort k = 128; k < 256; k += 32) {
        if (k == 192 && col < 128) {
            acc[0] = -acc[0];
            acc[1] = -acc[1];
        }
        auto left = pair.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
        auto right = pair.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
        auto sum = pair.template get_destination_cooperative_tensor<
            remove_addrspace_t<decltype(left)>, remove_addrspace_t<decltype(right)>, float>();
        _Pragma("clang loop unroll(full)") for (ushort i = 0; i < 2; ++i) {
            const ushort d = k + 16 * i;
            const auto f = as_type<vec<bfloat, 8>>(input[fragment_index(d / 16, page, lane, pages)]);
            const bool neg = flip_fragment(d, col);
            _Pragma("clang loop unroll(full)") for (ushort j = 0; j < 8; ++j) {
                left[8 * i + j] = f[j];
                const auto value = neg ? -base[j] : base[j];
                right[16 * i + j] = value;
                right[16 * i + j + 8] = value;
                sum[8 * i + j] = acc[i][j];
            }
        }
        pair.run(left, right, sum);
        _Pragma("clang loop unroll(full)") for (ushort i = 0; i < 2; ++i) {
            _Pragma("clang loop unroll(full)") for (ushort j = 0; j < 8; ++j)
                acc[i][j] = sum[8 * i + j];
        }
    }
    if (col < 128) acc[0] = -acc[0];
}

inline vec<bfloat, 8> rotated_fragment(const thread vec<float, 8>& sum) {
    vec<bfloat, 8> values;
    _Pragma("clang loop unroll(full)") for (ushort j = 0; j < 8; ++j) {
        // Negating the shared prefix can introduce -0. Keep subnormal FP32 sums intact.
        values[j] = bfloat(as_type<uint>(sum[j]) == 0x80000000u ? 0.f : sum[j]);
    }
    return values;
}

inline void emit_fragment(device bfloat* out, const thread vec<bfloat, 8>& values,
                          uint row, uint end, uint col, uint width) {
    _Pragma("clang loop unroll(full)") for (ushort r = 0; r < 2; ++r) {
        const uint live = row + 8 * r;
        if (live >= end) continue;
        bfloat4 v;
        _Pragma("clang loop unroll(full)") for (ushort j = 0; j < 4; ++j)
            v[j] = values[4 * r + j];
        *(device bfloat4*)(out + size_t(live) * width + col) = v;
    }
}

inline vec<bfloat, 8> expert_activation(const thread vec<float, 8> (&acc)[2]) {
    vec<bfloat, 8> up;
    _Pragma("clang loop unroll(full)") for (ushort j = 0; j < 8; ++j) {
        const float g = min(float(bfloat(acc[0][j])), 7.0f);
        const float u = clamp(float(bfloat(acc[1][j])), -7.0f, 7.0f);
        // The reference rounds the sigmoid input before exp converts it to base two.
        volatile float x = g * 1.702f;
        const float t = 1.0f / (1.0f + metal::exp(metal::abs(x)));
        up[j] = bfloat(g * (g < 0 ? t : 1.0f - t) * (u + 1.0f));
    }
    return up;
}
"#;

const BODY: &str = r#"
    constexpr uint OUT = GATE || ROTATED ? 2048 : 512;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32, lane = tid & 31;
    const short2 at = frag_coord(ushort(lane));
    const uint tile = threadgroup_position_in_grid.y;
    if (tile == uint(tiles_shape[0])) {
        const size_t rows = size_t(tokens_shape[0]);
        const size_t padded = ((rows + BUCKET - 1) / BUCKET) * BUCKET;
        for (size_t i = rows * (OUT / 4) + tid; i < padded * (OUT / 4); i += 512)
            ((device bfloat4*)out)[i] = bfloat4(0);
        return;
    }

    const uint expert = tiles[3 * tile];
    const uint begin = tiles[3 * tile + 1], end = tiles[3 * tile + 2];
    const uint down_row = expert * 512 + sg * 32 + at.y;
    float down_scale[4];
    channel_scales<CODEBOOK, 16>(sd, down_row, down_scale);
    const device bfloat* input[4];
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < 4; ++i) {
        const uint r = min(begin + 8 * i + at.y, end - 1);
        input[i] = a + size_t(tokens[r]) * 512 + at.x;
    }

    // Separate banks let a group start the next gate while its neighbours finish the down product.
    threadgroup uint4 activated[1024], rotated[1024];
    vec<float, 8> down[2][2];
    _Pragma("clang loop unroll(full)") for (ushort m = 0; m < 2; ++m) {
        down[m][0] = vec<float, 8>(0);
        down[m][1] = vec<float, 8>(0);
    }
    _Pragma("clang loop unroll(disable)")
    for (uint band = 0; band < 2048; band += 256) {
        const uint row = expert * 4096 + band + sg * 16 + at.y;
        float scale[4];
        channel_scales<CODEBOOK, 2048>(su, row, scale);
        vec<float, 8> gate[2][2];
        _Pragma("clang loop unroll(full)") for (ushort m = 0; m < 2; ++m) {
            gate[m][0] = vec<float, 8>(0);
            gate[m][1] = vec<float, 8>(0);
        }
        _Pragma("clang loop unroll(disable)")
        for (uint base = 0; base < 512; base += 32) {
            ushort4 packed[2];
            if constexpr (!CODEBOOK) {
                _Pragma("clang loop unroll(full)") for (ushort s = 0; s < 2; ++s)
                    packed[s] = expert_words<512, 2048>(wu, row, base + 16 * s + at.x);
            }
            _Pragma("clang loop unroll(full)") for (ushort s = 0; s < 2; ++s) {
                const uint k = base + 16 * s;
                vec<bfloat, 8> right[2];
                if constexpr (CODEBOOK)
                    weight_pair<true, 512, 2048>(wu, row, k + at.x, scale, right);
                else
                    expand_words(packed[s], scale, right);
                _Pragma("clang loop unroll(full)") for (ushort m = 0; m < 2; ++m) {
                    vec<bfloat, 8> left;
                    _Pragma("clang loop unroll(full)") for (ushort r = 0; r < 2; ++r) {
                        const bfloat4 value = *(const device bfloat4*)(input[2 * m + r] + k);
                        _Pragma("clang loop unroll(full)") for (ushort j = 0; j < 4; ++j)
                            left[4 * r + j] = value[j];
                    }
                    mul_frag<true, bfloat, bfloat, float>(gate[m][0], gate[m][1], left, right[0], right[1]);
                }
            }
        }
        _Pragma("clang loop unroll(full)") for (ushort m = 0; m < 2; ++m) {
            const auto value = table_activation(gate[m], lut);
            if constexpr (GATE)
                emit_fragment(out, value, begin + 16 * m + at.y, end, band + sg * 16 + at.x, OUT);
            else
                activated[fragment_index(sg, m, lane, 2)] = as_type<uint4>(value);
        }
        if constexpr (GATE) continue;
        // This also ends all reads of the previous rotated bank before we reuse it.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint page = sg / 8;
        const uint part = (sg % 8) / 4 * 8 + sg % 4;
        vec<float, 8> pair[2];
        rotate_pair(activated, pair, page, part * 16, lane, 2);
        _Pragma("clang loop unroll(full)") for (ushort n = 0; n < 2; ++n) {
            const auto value = rotated_fragment(pair[n]);
            const uint col = part + 4 * n;
            if constexpr (ROTATED)
                emit_fragment(out, value, begin + 16 * page + at.y, end, band + col * 16 + at.x, OUT);
            else
                rotated[fragment_index(col, page, lane, 2)] = as_type<uint4>(value);
        }
        // No group may start the next band while a neighbour still reads the activations.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr (ROTATED) continue;
        _Pragma("clang loop unroll(disable)")
        for (uint base = 0; base < 256; base += 32) {
            ushort4 packed[2];
            if constexpr (!CODEBOOK) {
                _Pragma("clang loop unroll(full)") for (ushort s = 0; s < 2; ++s)
                    packed[s] = expert_words<2048, 16>(wd, down_row, band + base + 16 * s + at.x);
            }
            _Pragma("clang loop unroll(full)") for (ushort s = 0; s < 2; ++s) {
                const uint k = base + 16 * s;
                vec<bfloat, 8> right[2];
                if constexpr (CODEBOOK)
                    weight_pair<true, 2048, 16>(wd, down_row, band + k + at.x, down_scale, right);
                else
                    expand_words(packed[s], down_scale, right);
                _Pragma("clang loop unroll(full)") for (ushort m = 0; m < 2; ++m) {
                    const auto left = as_type<vec<bfloat, 8>>(rotated[fragment_index(k / 16, m, lane, 2)]);
                    mul_frag<true, bfloat, bfloat, float>(down[m][0], down[m][1], left, right[0], right[1]);
                }
            }
        }
    }
    if constexpr (!GATE && !ROTATED) {
        _Pragma("clang loop unroll(full)") for (ushort m = 0; m < 2; ++m) {
            _Pragma("clang loop unroll(full)") for (ushort n = 0; n < 2; ++n) {
                vec<bfloat, 8> result;
                _Pragma("clang loop unroll(full)") for (ushort j = 0; j < 8; ++j)
                    result[j] = bfloat(down[m][n][j]);
                emit_fragment(out, result, begin + m * 16 + at.y, end, sg * 32 + n * 16 + at.x, OUT);
            }
        }
    }
"#;

#[cfg(test)]
pub(super) fn rotate_expert(x: &Array) -> Result<Array> {
    thread_local! {
        static ROTATE: MetalKernel = MetalKernel::new(
            "magi2_verify_rotation",
            &["x"],
            &["out"],
            r#"
    const uint band = threadgroup_position_in_grid.x * 256;
    const uint begin = threadgroup_position_in_grid.y * 32;
    const uint end = min(uint(x_shape[0]), begin + 32);
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid >> 5, lane = tid & 31;
    const short2 at = frag_coord(ushort(lane));
    threadgroup uint4 local[1024];
    for (uint m = 0; m < 2; ++m) {
        vec<bfloat, 8> value;
        for (ushort r = 0; r < 2; ++r) {
            const uint row = min(begin + 16 * m + 8 * r + at.y, end - 1);
            const size_t offset = size_t(row) * 2048 + band + sg * 16 + at.x;
            for (ushort j = 0; j < 4; ++j) value[4 * r + j] = x[offset + j];
        }
        local[fragment_index(sg, m, lane, 2)] = as_type<uint4>(value);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint page = sg / 8;
    const uint part = (sg % 8) / 4 * 8 + sg % 4;
    vec<float, 8> pair[2];
    rotate_pair(local, pair, page, part * 16, lane, 2);
    for (ushort i = 0; i < 2; ++i) {
        const auto value = rotated_fragment(pair[i]);
        emit_fragment(out, value, begin + 16 * page + at.y, end, band + (part + 4 * i) * 16 + at.x, 2048);
    }
"#,
            MetalKernelOptions {
                header: [MPP_HEADER, super::WEIGHT_PAIR, HEADER].concat(),
                ensure_row_contiguous: true,
                atomic_outputs: false,
            },
        ).expect("MAGI-2 rotation test");
    }
    ensure!(matches!(x.shape(), [rows, 2048] if *rows > 0) && x.dtype() == Dtype::Bfloat16);
    let rows = x.shape()[0];
    let mut out = ROTATE.with(|kernel| unsafe {
        kernel.apply(
            &[x],
            &[MetalKernelOutput {
                shape: x.shape().to_vec(),
                dtype: Dtype::Bfloat16,
            }],
            (4096, (rows - 1) / 32 + 1, 1),
            (512, 1, 1),
            MetalKernelApplyOptions::default(),
        )
    })?;
    Ok(out.pop().unwrap())
}
