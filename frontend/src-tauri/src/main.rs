#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::net::TcpStream;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};
use tauri::{Manager, RunEvent};

struct BackendState(Mutex<Option<Child>>);

fn wait_for_backend(port: u16, timeout_secs: u64) {
    let addr = format!("127.0.0.1:{}", port);
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(timeout_secs) {
        if let Ok(mut stream) = TcpStream::connect(&addr) {
            use std::io::Write;
            let _ = stream.write_all(b"GET /api/health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
            return;
        }
        std::thread::sleep(Duration::from_millis(200));
    }
}

fn spawn_backend(app: &tauri::App) -> Option<Child> {
    let port = "18421";
    let res_dir = app.path().resource_dir().ok();

    if cfg!(debug_assertions) {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let backend_dir = manifest_dir.join("..").join("..").join("backend");
        let venv_py = backend_dir.join(".venv").join("bin").join("python");
        let py_bin = if venv_py.exists() {
            venv_py
        } else {
            PathBuf::from("python3")
        };
        Command::new(py_bin)
            .args(["-m", "uvicorn", "main:app", "--host", "127.0.0.1", "--port", port])
            .current_dir(&backend_dir)
            .env("PYTORCH_ENABLE_MPS_FALLBACK", "1")
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit())
            .spawn()
            .ok()
    } else if let Some(rdir) = res_dir {
        let bin_path = rdir.join("resources").join("backend").join("voxforge-backend");
        let fallback_bin = rdir.join("backend").join("voxforge-backend");
        let exe = if bin_path.exists() { bin_path } else { fallback_bin };

        let ffmpeg_res = if rdir.join("resources").join("bin").join("ffmpeg").exists() {
            rdir.join("resources").join("bin")
        } else {
            rdir.join("bin")
        };

        let log_dir = std::env::var_os("HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("/tmp"))
            .join("Library")
            .join("Application Support")
            .join("VoxForgeStudio");
        let _ = std::fs::create_dir_all(&log_dir);
        let log_file = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(log_dir.join("backend.log"))
            .ok();
        let stdout = log_file
            .as_ref()
            .and_then(|f| f.try_clone().ok())
            .map(Stdio::from)
            .unwrap_or_else(Stdio::null);
        let stderr = log_file.map(Stdio::from).unwrap_or_else(Stdio::null);

        Command::new(&exe)
            .env("VOXFORGE_PORT", port)
            .env("PYTORCH_ENABLE_MPS_FALLBACK", "1")
            .env("VOXFORGE_FFMPEG_PATH", ffmpeg_res.join("ffmpeg"))
            .env("VOXFORGE_FFPROBE_PATH", ffmpeg_res.join("ffprobe"))
            .stdout(stdout)
            .stderr(stderr)
            .spawn()
            .ok()
    } else {
        None
    }
}

fn main() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_shell::init())
        .manage(BackendState(Mutex::new(None)))
        .setup(|app| {
            let child = spawn_backend(app);
            if let Some(state) = app.try_state::<BackendState>() {
                if let Ok(mut guard) = state.0.lock() {
                    *guard = child;
                }
            }
            std::thread::spawn(|| {
                wait_for_backend(18421, 20);
            });
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building VoxForge Studio");

    app.run(|app_handle, event| {
        if let RunEvent::Exit = event {
            if let Some(state) = app_handle.try_state::<BackendState>() {
                if let Ok(mut guard) = state.0.lock() {
                    if let Some(mut child) = guard.take() {
                        let _ = child.kill();
                        let _ = child.wait();
                    }
                }
            }
        }
    });
}
