use anyhow::{Result, ensure};
use clap::Args;
use serde::Serialize;

use crate::model::MAGI2;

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
    /// Maximum number of experts resident in a single dispatch.
    #[arg(long, default_value_t = 16)]
    pub experts_per_batch: usize,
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
    pub experts_per_batch: usize,
    pub packed_expert_batch_bytes: u64,
    pub transformer_bytes: u64,
    pub uncached_bytes_for_all_steps: u64,
}

impl Request {
    pub fn plan(&self) -> Result<Plan> {
        ensure!(
            self.fps == 12.5 || self.fps == 25.,
            "fps must be 12.5 or 25"
        );
        ensure!(
            self.seconds > 0. && self.seconds <= 30.,
            "duration must be in (0, 30] seconds"
        );
        ensure!(self.steps != 0, "steps must be positive");
        ensure!(
            (1..=MAGI2.experts).contains(&self.experts_per_batch),
            "expert batch must be in 1..={}",
            MAGI2.experts
        );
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
        let bytes = 244_853_249_152u64;
        let one_expert = 3 * MAGI2.expert_dim * MAGI2.expert_hidden / 2
            + size_of::<f32>() * (2 * MAGI2.expert_hidden + MAGI2.expert_dim);
        Ok(Plan {
            video_grid: grid,
            frames,
            fps: self.fps,
            hold_last_frame: hold == 1,
            video_tokens: video,
            audio_tokens: audio,
            max_text_tokens,
            residual_bytes_without_text: (video + audio) * MAGI2.residual_width() * 2,
            steps: self.steps,
            experts_per_batch: self.experts_per_batch,
            packed_expert_batch_bytes: (one_expert * self.experts_per_batch) as u64,
            transformer_bytes: bytes,
            uncached_bytes_for_all_steps: bytes * u64::from(self.steps),
        })
    }
}

#[cfg(any(
    test,
    all(feature = "metal", target_os = "macos", target_arch = "aarch64")
))]
impl Plan {
    pub fn time(&self, i: u16) -> [f32; 2] {
        let t = f32::from(self.steps - i) / f32::from(self.steps);
        [7., 3.].map(|k| k * t / (1. + (k - 1.) * t))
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

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn time_and_space_have_distinct_origins() {
        let plan = Request {
            width: 32,
            height: 32,
            seconds: 0.4,
            fps: 12.5,
            steps: 16,
            experts_per_batch: 8,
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
