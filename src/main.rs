use std::process::ExitCode;

use ascii_image_studio::cli::{AppMode, Cli};
use ascii_image_studio::pipeline::{load_rgb_grid, pixelize, save_pixel_grid};
use ascii_image_studio::video::{is_video_input, process_video};
use ascii_image_studio::web::serve_ui;
use clap::Parser;

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("错误: {error:#}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> anyhow::Result<()> {
    match cli.into_mode()? {
        AppMode::Ui(opts) => serve_ui(&opts),
        AppMode::Process {
            input,
            pixel: cfg,
            video: video_cfg,
            output: output_path,
        } => {
            if is_video_input(&input) {
                let summary = process_video(&input, &output_path, &cfg, &video_cfg)?;
                println!(
                    "Saved video {}x{} ({}x{} @ {}x, {} frames @ {:.2} fps, {} shot(s)) -> {}",
                    summary.out_width,
                    summary.out_height,
                    summary.grid_width,
                    summary.grid_height,
                    summary.scale,
                    summary.frames,
                    summary.fps,
                    summary.shots,
                    output_path.display()
                );
                return Ok(());
            }

            let src = load_rgb_grid(&input)?;
            let grid = pixelize(&src, &cfg)?;
            let scale = cfg.scale.resolve(grid.width);
            let (out_w, out_h) = save_pixel_grid(&grid, scale, &output_path)?;
            println!(
                "Saved {out_w}x{out_h} ({}x{} @ {scale}x, {} colors) -> {}",
                grid.width,
                grid.height,
                grid.unique_color_count(),
                output_path.display()
            );
            Ok(())
        }
    }
}
