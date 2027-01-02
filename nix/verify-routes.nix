{
  fetchurl,
  jq,
  lib,
  runCommand,
  rust-bin,
  unzip,
}:
let
  version = "0.2026.12.20.7c69201";
  rust = rust-bin.stable."1.100.1".minimal;
  archive = fetchurl {
    url = "https://github.com/verus-lang/verus/releases/download/release/${version}/verus-${version}-arm64-macos.zip";
    hash = "sha256-K00XNpyOjhnSBFXNqKwFdoXA8HNUg+qWT5n0x7pWYnw=";
  };
  source = lib.fileset.toSource {
    root = ../src/engine;
    fileset = lib.fileset.unions [
      ../src/engine/routes.rs
      ../src/engine/routes
      ../src/engine/tiles.rs
      ../src/engine/nibble.rs
      ../src/engine/io_plan.rs
      ../src/engine/refiner_grid.rs
    ];
  };
in
runCommand "magi2-verify-routes"
  {
    nativeBuildInputs = [
      jq
      unzip
    ];
  }
  ''
    unzip -q ${archive}
    cd verus-arm64-macos
    export DYLD_FALLBACK_LIBRARY_PATH=${rust}/lib VERUS_Z3_PATH="$PWD/z3"

    verify_crate() {
      local name="$1"
      local file="$2"
      local out_json="$3"
      shift 3
      ./rust_verify --sysroot ${rust} --edition=2024 --crate-type=lib --crate-name "$name" \
        --no-cheating --time-expanded --output-json --num-threads 1 "$file" > "$out_json"
      jq -e --arg prefix "$name::" --args '
        [."times-ms".smt."smt-run-module-times"[]."function-breakdown"[]
          | select(.success) | .function | ltrimstr($prefix)] as $verified |
        ($ARGS.positional - $verified) as $missing |
        if ($missing | length) > 0 then error("Missing proofs in \($prefix): \($missing)")
        else ."verification-results" | .success and ."is-verifying-entire-crate" and .errors == 0
        end
      ' "$@" < "$out_json"
    }

    verify_crate magi2_routes ${source}/routes.rs routes.json \
      buckets dispatch dispatch_windows group_bounds routing_is_lossless batch_size_preserves_restore
    verify_crate magi2_tiles ${source}/tiles.rs tiles.json \
      plan_tiles band_swizzle band_unswizzle band_swizzle_is_bijection projection_matrix_rows gate_partitions stream_projection_splits narrow_bank restore_bank_matches_concatenation \
      mlp_matrix_rows mlp_projection_tail mlp_modality_row mlp_column_slot mlp_grid_bounds mlp_rotated_columns \
      outer_matrix_rows modal_qkv_rows modal_qkv_tile outer_projection_tail outer_projection_bounds residual_rms_order residual_quartet residual_group \
      attention_output_rows attention_output_threads attention_output_partition attention_output_offsets \
      qkv_matrix_rows qkv_grid_threads qkv_single_partition qkv_tile_writer qkv_packed_cell qkv_head_offsets \
      attention_bank_elements attention_block_maximum attention_head_group attention_query_tile attention_shared_fragment attention_reads_the_written_cell attention_covers_the_block \
      rotation_fragment_sign rotation_column_pair rotation_lane_sign rotation_panel_signs rotation_accumulator_signs rotation_tile_writer rotation_tile_reader expert_weight_planes expert_band_offsets expert_down_writer rotation_column_layout
    verify_crate magi2_nibble ${source}/nibble.rs nibble.json \
      direct_signed_nibble signed_nibble_matches_xor_affine halfword_nibble_matches_xor_affine masked_byte_nibble
    verify_crate magi2_io_plan ${source}/io_plan.rs io_plan.json \
      "ReadWorkers::take_slot" plan_readers fits_ram_budget can_skip_step \
      slot_exclusivity gpu_must_release_before_worker_rewrite pool_capacity bucket_rows \
      convrot_rows convrot_padding vector_tail_rows full_chunk_takes_matrix page_shift page_word_shift packed_capacity page_parts
    verify_crate magi2_refiner_grid ${source}/refiner_grid.rs refiner_grid.json \
      invert_permutation refiner_voxel_count

    jq -s '{
      routes: .[0]."verification-results",
      tiles: .[1]."verification-results",
      nibble: .[2]."verification-results",
      io_plan: .[3]."verification-results",
      refiner_grid: .[4]."verification-results"
    }' routes.json tiles.json nibble.json io_plan.json refiner_grid.json > "$out"
  ''
