use anyhow::{Result, ensure};
use clap::Args;
use serde::Serialize;

use crate::model::{Encoding, MAGI2};

#[derive(Args, Clone, Debug)]
pub struct Request {
    #[arg(long, default_value_t = 640)]
    pub width: u32,
    #[arg(long, default_value_t = 352)]
    pub height: u32,
    #[arg(long, default_value_t = 5.)]
    pub seconds: f64,
    #[arg(long, default_value_t = 12.5)]
    pub fps: f64,
    #[arg(long, default_value_t = 16)]
    pub steps: u16,
    /// Use ten paired steps with Euler video and second-order audio. Changes the output.
    #[arg(long, conflicts_with = "steps")]
    pub fast: bool,
    /// Use Metal 4 INT8 activation and attention kernels. Changes routing and output.
    #[arg(long)]
    pub w4a8: bool,
    /// Use the original MLX gather_qmm expert projections for comparison.
    #[arg(long, conflicts_with = "w4a8")]
    pub mlx_experts: bool,
    /// Maximum number of adjacent experts per Metal batch.
    #[arg(long, default_value_t = 16)]
    pub experts_per_batch: usize,
    /// Number of routed MoE layers to keep resident in unified RAM across denoising steps (~6.4 GiB each).
    #[arg(long, default_value_t = 0)]
    pub ram_cache_layers: usize,
    /// Adaptive first-block residual step-cache threshold (0 disables; e.g. 0.18 skips redundant middle steps).
    #[arg(long, default_value_t = 0.0)]
    pub step_cache: f32,
}

#[derive(Debug, Serialize)]
pub struct Plan {
    pub video_grid: [usize; 3],
    pub frames: usize,
    pub fps: f64,
    pub hold_last_frame: bool,
    pub video_tokens: usize,
    pub audio_tokens: usize,
    pub max_text_tokens: usize,
    pub residual_bytes_without_text: usize,
    pub steps: u16,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub fast: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub w4a8: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub mlx_experts: bool,
    pub experts_per_batch: usize,
    pub ram_cache_layers: usize,
    #[serde(skip_serializing_if = "is_zero_f32")]
    pub step_cache: f32,
}

#[derive(Serialize)]
pub struct Report<'a> {
    #[serde(flatten)]
    clip: &'a Plan,
    encoding: Encoding,
    packed_expert_batch_bytes: u64,
    transformer_bytes: u64,
    uncached_bytes_for_all_steps: u64,
}

impl Plan {
    pub fn validate_encoding(&self, encoding: Encoding) -> Result<()> {
        ensure!(
            encoding == Encoding::Signed
                || (!self.w4a8 && !self.mlx_experts && self.ram_cache_layers == 0),
            "codebook weights use streamed BF16 projections. Omit --w4a8, --mlx-experts and --ram-cache-layers"
        );
        Ok(())
    }

    pub fn report(&self, encoding: Encoding) -> Result<Report<'_>> {
        self.validate_encoding(encoding)?;
        let transformer_bytes = encoding.transformer_bytes();
        Ok(Report {
            clip: self,
            encoding,
            packed_expert_batch_bytes: (encoding.expert_bytes() * self.experts_per_batch) as u64,
            transformer_bytes,
            uncached_bytes_for_all_steps: transformer_bytes * u64::from(self.steps),
        })
    }
}
impl Request {
    pub fn validate_geometry(&self) -> Result<()> {
        for dim in [self.width, self.height] {
            ensure!(
                dim >= 32 && dim.is_multiple_of(16),
                "width and height must be multiples of 16 and at least 32"
            );
        }
        ensure!(
            u64::from(self.width) * u64::from(self.height) <= 1280 * 720,
            "the supported pixel budget is 1280 × 720"
        );

        ensure!(
            self.fps == 12.5 || self.fps == 25.,
            "fps must be 12.5 or 25"
        );
        ensure!(
            self.seconds > 0. && self.seconds <= 30.,
            "duration must be in (0, 30] seconds"
        );
        Ok(())
    }

    pub fn plan(&self) -> Result<Plan> {
        self.validate_geometry()?;
        let steps = if self.fast { 10 } else { self.steps };
        ensure!(steps != 0, "steps must be positive");
        ensure!(
            (1..=MAGI2.experts).contains(&self.experts_per_batch),
            "expert batch must be in 1..={}",
            MAGI2.experts
        );
        ensure!(
            !self.mlx_experts || self.ram_cache_layers == 0,
            "the MLX comparison path does not cache routed layers"
        );
        let routed_layers = MAGI2.layers - 2 * MAGI2.outer;
        ensure!(
            self.ram_cache_layers <= routed_layers,
            "ram-cache-layers must be in 0..={routed_layers}"
        );
        ensure!(
            self.step_cache.is_finite() && self.step_cache >= 0.0,
            "step-cache must be non-negative and finite"
        );
        let wanted = self.fps * self.seconds;
        let wanted = if (wanted - wanted.round()).abs() < 1e-6 {
            wanted.round()
        } else {
            wanted
        };
        let hold = usize::from(self.fps == 25.);
        let t = 1 + ((wanted - 1. - hold as f64) / 4.).ceil().max(0.) as usize;
        let frames = 1 + 4 * (t - 1) + hold;
        let grid = [t, self.height as usize / 16, self.width as usize / 16];
        let audio = (frames as f64 * 44100. / (self.fps * 1024.)).ceil() as usize;
        let video = grid.iter().product::<usize>();
        let max_text_tokens = MAGI2.max_text_tokens(video + audio)?;
        Ok(Plan {
            video_grid: grid,
            frames,
            fps: self.fps,
            hold_last_frame: hold == 1,
            video_tokens: video,
            audio_tokens: audio,
            max_text_tokens,
            residual_bytes_without_text: (video + audio) * MAGI2.residual_width() * 2,
            steps,
            fast: self.fast,
            w4a8: self.w4a8,
            mlx_experts: self.mlx_experts,
            experts_per_batch: self.experts_per_batch,
            ram_cache_layers: self.ram_cache_layers,
            step_cache: self.step_cache,
        })
    }
}

#[cfg(any(
    test,
    all(feature = "metal", target_os = "macos", target_arch = "aarch64")
))]
pub struct Step {
    pub time: [f32; 2],
    pub delta: [f32; 2],
    pub audio_ab2: Option<[f32; 2]>,
}

#[cfg(any(
    test,
    all(feature = "metal", target_os = "macos", target_arch = "aarch64")
))]
impl Plan {
    fn time(&self, i: u16) -> [f32; 2] {
        let t = f32::from(self.steps - i) / f32::from(self.steps);
        [7., 3.].map(|k| k * t / (1. + (k - 1.) * t))
    }

    pub fn step(&self, i: u16) -> Step {
        if !self.fast {
            let time = self.time(i);
            let next = self.time(i + 1);
            return Step {
                time,
                delta: [time[0] - next[0], time[1] - next[1]],
                audio_ab2: None,
            };
        }
        // Form the intervals before rounding the model's conditioning times to f32.
        let paired = |index: u16| {
            let u = (f64::from(self.steps - index) / f64::from(self.steps)).powf(1.25);
            [7.0, 3.0].map(|k| k * u / (1. + (k - 1.) * u))
        };
        let [v, a] = paired(i);
        let [next_v, next_a] = paired(i + 1);
        let da = a - next_a;
        // The last clean-up step stays first order to avoid extrapolating across the endpoint.
        let audio_ab2 = (i > 0 && i + 1 < self.steps).then(|| {
            let ratio = (da / (paired(i - 1)[1] - a)).min(1.2);
            [(1. + 0.5 * ratio) as f32, (-0.5 * ratio) as f32]
        });
        Step {
            time: [v as f32, a as f32],
            delta: [(v - next_v) as f32, da as f32],
            audio_ab2,
        }
    }

    pub fn positions(&self, text: usize) -> Vec<[f32; 4]> {
        let [t, h, w] = self.video_grid;
        // MAGI-2 uses the rounded rate in its position clock, even though audio has a 1,024-sample hop.
        let span = ((1 + 4 * (t - 1)) as f64 / self.fps).max(self.audio_tokens as f64 / 43.066);
        let mut coords = Vec::with_capacity(self.video_tokens + self.audio_tokens + text);
        for frame in 0..t {
            let position = if frame == 0 {
                0.
            } else {
                let first = 1. / self.fps;
                first + (frame as f64 - 0.5) * ((span - first) / (t - 1) as f64)
            };
            for y in 0..h {
                for x in 0..w {
                    coords.push([
                        0.,
                        (position * 5.) as f32,
                        y as f32 - (h - 1) as f32 / 2.,
                        x as f32 - (w - 1) as f32 / 2.,
                    ]);
                }
            }
        }
        for i in 0..self.audio_tokens {
            coords.push([
                1.,
                ((i as f64 + 0.5) * span * 5. / self.audio_tokens as f64) as f32,
                0.,
                0.,
            ]);
        }
        coords.extend((0..text).map(|i| [(2 + i) as f32, 0., 0., 0.]));
        coords
    }
}

fn is_zero_f32(v: &f32) -> bool {
    *v == 0.0
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fast_steps_share_one_clock_and_use_history_only_in_the_middle() {
        let plan = Request {
            width: 32,
            height: 32,
            seconds: 0.4,
            fps: 12.5,
            steps: 16,
            fast: true,
            w4a8: false,
            mlx_experts: false,
            experts_per_batch: 8,
            ram_cache_layers: 0,
            step_cache: 0.0,
        }
        .plan()
        .unwrap();
        assert_eq!(plan.steps, 10);
        let mut total = [0.0; 2];
        for i in 0..10 {
            let s = plan.step(i);
            assert_eq!(s.audio_ab2.is_some(), (1..9).contains(&i));
            for (j, sum) in total.iter_mut().enumerate() {
                assert!(s.delta[j] > 0.0);
                assert!((s.time[j] + *sum - 1.0_f32).abs() < 2e-7);
                *sum += s.delta[j];
            }
            let [v, a] = s.time;
            assert!((v / (7. - 6. * v) - a / (3. - 2. * a)).abs() < 5e-7);
            if let Some([cur, prev]) = s.audio_ab2 {
                assert!((cur + prev - 1.0).abs() < 2e-7);
                assert!((-0.6..0.0).contains(&prev));
            }
        }
        assert!(total.iter().all(|x| (x - 1.0_f32).abs() < 2e-7));
        assert_eq!(plan.step(5).time, [0.835_480_3, 0.685_179_6]);
        assert_eq!(plan.step(5).delta, [0.069_916_12, 0.101_928_63]);
        assert_eq!(plan.step(5).audio_ab2, Some([1.597_499_4, -0.597_499_3]));
        assert_eq!(plan.step(9).delta, plan.step(9).time);
    }

    #[test]
    fn time_and_space_have_distinct_origins() {
        let plan = Request {
            width: 32,
            height: 32,
            seconds: 0.4,
            fps: 12.5,
            steps: 16,
            fast: false,
            w4a8: false,
            mlx_experts: false,
            experts_per_batch: 8,
            ram_cache_layers: 0,
            step_cache: 0.0,
        }
        .plan()
        .unwrap();
        assert_eq!(plan.time(0), [1., 1.]);
        assert_eq!(plan.time(8), [0.875, 0.75]);
        assert_eq!(plan.time(16), [0., 0.]);
        let c = plan.positions(2);
        assert_eq!(c[0], [0., 0., -0.5, -0.5]);
        assert_eq!(c[3], [0., 0., 0.5, 0.5]);
        assert_eq!(c[8][0], 1.);
        assert!(c[8][1] > 0.);
        assert_eq!(c[c.len() - 1], [3., 0., 0., 0.]);
    }
}
