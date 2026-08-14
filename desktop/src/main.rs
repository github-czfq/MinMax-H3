#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use anyhow::{bail, Context, Result};
use rand::{distr::Alphanumeric, Rng};
use serde::Serialize;
use std::{
    env,
    fs::{self, File},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::Mutex,
    thread,
    time::Duration,
};
use tauri::{Manager, WebviewUrl, WebviewWindowBuilder, WindowEvent};

#[cfg(windows)]
use std::os::windows::process::CommandExt;
#[cfg(windows)]
use std::sync::Arc;

#[cfg(windows)]
use windows_sys::Win32::{
    Foundation::{CloseHandle, FILETIME, HANDLE, WAIT_FAILED, WAIT_OBJECT_0, WAIT_TIMEOUT},
    System::{
        JobObjects::{
            AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
            SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
            JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        },
        LibraryLoader::GetModuleHandleW,
        Threading::{
            GetProcessTimes, OpenProcess, WaitForSingleObject, INFINITE,
            PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_SET_QUOTA, PROCESS_SYNCHRONIZE,
            PROCESS_TERMINATE,
        },
    },
    UI::WindowsAndMessaging::{
        LoadImageW, MessageBoxW, SendMessageW, ICON_BIG, ICON_SMALL, IMAGE_ICON, LR_DEFAULTCOLOR,
        LR_SHARED, MB_ICONERROR, MB_OK, WM_SETICON,
    },
};

#[cfg(windows)]
const CREATE_NEW_CONSOLE: u32 = 0x0000_0010;
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;
const PORTABLE_LAUNCH_MARKER: &str = "H3_STUDIO_PORTABLE_LAUNCHED";
const PORTABLE_LAUNCHER_PID: &str = "H3_STUDIO_LAUNCHER_PID";
const PORTABLE_LAUNCHER_STARTED_FILETIME: &str = "H3_STUDIO_LAUNCHER_STARTED_FILETIME";

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct BackendInfo {
    api_base: String,
    token: String,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DistributionMode {
    Development,
    Portable,
    Installed,
}

impl DistributionMode {
    fn detect() -> Self {
        match env::var("H3_STUDIO_DISTRIBUTION")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "portable" => Self::Portable,
            "installed" => Self::Installed,
            "development" if cfg!(debug_assertions) => Self::Development,
            _ if cfg!(debug_assertions) => Self::Development,
            _ => Self::Installed,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Development => "development",
            Self::Portable => "portable",
            Self::Installed => "installed",
        }
    }

    fn strict_runtime(self) -> bool {
        self != Self::Development
    }
}

#[derive(Debug)]
struct StorageLayout {
    data_root: PathBuf,
    library_root: PathBuf,
    model_roots: Vec<PathBuf>,
}

#[cfg(windows)]
struct BackendJob(HANDLE);

#[cfg(windows)]
unsafe impl Send for BackendJob {}
#[cfg(windows)]
unsafe impl Sync for BackendJob {}

#[cfg(windows)]
impl Drop for BackendJob {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { CloseHandle(self.0) };
        }
    }
}

struct BackendProcess {
    child: Mutex<Option<Child>>,
    #[cfg(windows)]
    _job: Option<BackendJob>,
}

struct LaunchedBackend {
    backend: BackendInfo,
    child: Child,
    #[cfg(windows)]
    backend_job: Option<BackendJob>,
}

#[cfg(windows)]
struct LauncherProcessHandle(HANDLE);

#[cfg(windows)]
unsafe impl Send for LauncherProcessHandle {}
#[cfg(windows)]
unsafe impl Sync for LauncherProcessHandle {}

#[cfg(windows)]
impl Drop for LauncherProcessHandle {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { CloseHandle(self.0) };
        }
    }
}

#[cfg(windows)]
type LauncherGuard = Arc<LauncherProcessHandle>;

#[cfg(not(windows))]
#[derive(Clone)]
struct LauncherGuard;

#[cfg(windows)]
fn filetime_value(value: FILETIME) -> u64 {
    (u64::from(value.dwHighDateTime) << 32) | u64::from(value.dwLowDateTime)
}

#[cfg(windows)]
fn launcher_process_handle(mode: DistributionMode) -> Result<Option<LauncherGuard>> {
    if mode != DistributionMode::Portable
        || env::var_os(PORTABLE_LAUNCH_MARKER).as_deref() != Some(std::ffi::OsStr::new("1"))
    {
        return Ok(None);
    }

    let pid = env::var(PORTABLE_LAUNCHER_PID)
        .context("portable launcher process ID is missing")?
        .parse::<u32>()
        .context("portable launcher process ID is invalid")?;
    let expected_started = env::var(PORTABLE_LAUNCHER_STARTED_FILETIME)
        .context("portable launcher start time is missing")?
        .parse::<u64>()
        .context("portable launcher start time is invalid")?;
    let handle = unsafe {
        OpenProcess(
            PROCESS_SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION,
            0,
            pid,
        )
    };
    if handle.is_null() {
        bail!(
            "portable launcher process is unavailable: {}",
            std::io::Error::last_os_error()
        )
    }
    let handle = Arc::new(LauncherProcessHandle(handle));
    let mut created = FILETIME::default();
    let mut exited = FILETIME::default();
    let mut kernel = FILETIME::default();
    let mut user = FILETIME::default();
    if unsafe { GetProcessTimes(handle.0, &mut created, &mut exited, &mut kernel, &mut user) } == 0 {
        bail!(
            "portable launcher identity could not be verified: {}",
            std::io::Error::last_os_error()
        )
    }
    if filetime_value(created) != expected_started {
        bail!("portable launcher identity changed before desktop startup")
    }
    if !launcher_is_running(&handle)? {
        bail!("portable launcher closed before desktop startup")
    }
    Ok(Some(handle))
}

#[cfg(not(windows))]
fn launcher_process_handle(_mode: DistributionMode) -> Result<Option<LauncherGuard>> {
    Ok(None)
}

#[cfg(windows)]
fn launcher_is_running(handle: &LauncherGuard) -> Result<bool> {
    match unsafe { WaitForSingleObject(handle.0, 0) } {
        WAIT_TIMEOUT => Ok(true),
        WAIT_OBJECT_0 => Ok(false),
        WAIT_FAILED => bail!(
            "portable launcher status check failed: {}",
            std::io::Error::last_os_error()
        ),
        status => bail!("portable launcher returned unexpected wait status {status}"),
    }
}

#[cfg(not(windows))]
fn launcher_is_running(_handle: &LauncherGuard) -> Result<bool> {
    Ok(true)
}

#[cfg(windows)]
fn wait_for_launcher_exit(handle: &LauncherGuard) -> Result<()> {
    match unsafe { WaitForSingleObject(handle.0, INFINITE) } {
        WAIT_OBJECT_0 => Ok(()),
        WAIT_FAILED => bail!(
            "portable launcher wait failed: {}",
            std::io::Error::last_os_error()
        ),
        status => bail!("portable launcher returned unexpected wait status {status}"),
    }
}

#[cfg(not(windows))]
fn wait_for_launcher_exit(_handle: &LauncherGuard) -> Result<()> {
    Ok(())
}

#[cfg(windows)]
fn apply_windows_icons(window: &tauri::WebviewWindow) -> Result<()> {
    const APP_ICON_RESOURCE: usize = 32512;
    let hwnd = window.hwnd()?.0;
    let scale_factor = window.scale_factor()?.clamp(1.0, 4.0);
    unsafe {
        let module = GetModuleHandleW(std::ptr::null());
        if module.is_null() {
            bail!("failed to locate the desktop executable module")
        }
        for (icon_type, logical_size) in [
            (ICON_SMALL, 16.0_f64),
            (ICON_BIG, 32.0_f64),
        ] {
            let size = (logical_size * scale_factor).round() as i32;
            let icon = LoadImageW(
                module,
                APP_ICON_RESOURCE as *const u16,
                IMAGE_ICON,
                size,
                size,
                LR_DEFAULTCOLOR | LR_SHARED,
            );
            if icon.is_null() {
                bail!("failed to load Windows icon resource at the requested system size")
            }
            SendMessageW(
                hwnd,
                WM_SETICON,
                icon_type as usize,
                icon as isize,
            );
        }
    }
    Ok(())
}

#[cfg(windows)]
fn show_startup_error(error: &str) {
    let log_dir = env::var_os("H3_STUDIO_DATA_DIR")
        .map(PathBuf::from)
        .map(|path| path.join("logs"))
        .or_else(|| {
            env::current_exe()
                .ok()
                .and_then(|path| path.parent().map(|parent| parent.join("data/logs")))
        })
        .map(|path| path.display().to_string())
        .unwrap_or_else(|| "data/logs".to_string());
    let title: Vec<u16> = "MiniMax H3 Studio"
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();
    let body: Vec<u16> = format!(
        "H3 Studio 启动失败。\n\n{error}\n\n请检查日志目录：\n{log_dir}"
    )
    .encode_utf16()
    .chain(std::iter::once(0))
    .collect();
    unsafe {
        MessageBoxW(
            std::ptr::null_mut(),
            body.as_ptr(),
            title.as_ptr(),
            MB_OK | MB_ICONERROR,
        );
    }
}

#[cfg(windows)]
fn relaunch_portable_through_launcher() -> Result<bool> {
    if env::var_os(PORTABLE_LAUNCH_MARKER).as_deref() == Some(std::ffi::OsStr::new("1")) {
        return Ok(false);
    }

    let executable = env::current_exe().context("portable executable path is unavailable")?;
    let root = executable
        .parent()
        .context("portable executable has no parent directory")?;
    let configuration = root.join("config/portable.json");
    let launcher = root.join("Start-H3-Studio.ps1");
    if !configuration.is_file() || !launcher.is_file() {
        return Ok(false);
    }

    let powershell = env::var_os("SystemRoot")
        .map(PathBuf::from)
        .map(|path| path.join("System32/WindowsPowerShell/v1.0/powershell.exe"))
        .filter(|path| path.is_file())
        .unwrap_or_else(|| PathBuf::from("powershell.exe"));
    let mut command = Command::new(powershell);
    command
        .args([
            "-NoLogo",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
        ])
        .arg(&launcher)
        .args(env::args_os().skip(1))
        .current_dir(root)
        .env(PORTABLE_LAUNCH_MARKER, "1")
        .creation_flags(CREATE_NEW_CONSOLE)
        .spawn()
        .context("failed to open the portable detailed-log launcher")?;
    Ok(true)
}

#[cfg(not(windows))]
fn show_startup_error(error: &str) {
    eprintln!("MiniMax H3 Studio startup failed: {error}");
}

#[cfg(windows)]
fn attach_kill_on_close_job(child: &Child) -> Result<BackendJob> {
    unsafe {
        let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
        if job.is_null() {
            bail!("failed to create Windows job object")
        }
        let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            &info as *const _ as *const _,
            std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        ) == 0
        {
            CloseHandle(job);
            bail!("failed to configure Windows job object")
        }
        let process = OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, 0, child.id());
        if process.is_null() {
            CloseHandle(job);
            bail!("failed to open backend process for job assignment")
        }
        let assigned = AssignProcessToJobObject(job, process);
        CloseHandle(process);
        if assigned == 0 {
            CloseHandle(job);
            bail!("failed to assign backend process to Windows job object")
        }
        Ok(BackendJob(job))
    }
}

fn workspace_root(app: &tauri::App, mode: DistributionMode) -> Result<PathBuf> {
    if mode != DistributionMode::Installed {
        if let Some(root) = env::var_os("H3_STUDIO_ROOT") {
            return Ok(PathBuf::from(root));
        }
    }
    if mode == DistributionMode::Development {
        return Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .map(Path::to_path_buf)
            .context("desktop crate has no workspace parent");
    }
    app.path()
        .resource_dir()
        .context("application resource directory is unavailable")
}

fn python_command(root: &Path, mode: DistributionMode) -> Result<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(explicit) = env::var_os("H3_STUDIO_PYTHON") {
        let explicit = PathBuf::from(explicit);
        if mode.strict_runtime() && !path_is_within(&explicit, root) {
            bail!("release runtime override must remain inside the application resources")
        }
        candidates.push(explicit);
    }
    candidates.push(root.join("runtime/python/python.exe"));
    if mode == DistributionMode::Development {
        candidates.extend([
            root.join("data/runtime/python311/python.exe"),
            root.join("backend/.venv/Scripts/python.exe"),
            root.join(".venv/Scripts/python.exe"),
            root.join(".venv-h3/Scripts/python.exe"),
        ]);
    }
    if let Some(found) = candidates.into_iter().find(|candidate| candidate.is_file()) {
        return Ok(found);
    }
    if mode.strict_runtime() {
        bail!(
            "the bundled CPython runtime is missing: {}. Release builds never use system Python",
            root.join("runtime/python/python.exe").display()
        )
    }
    Ok(PathBuf::from("python"))
}

fn path_is_within(candidate: &Path, root: &Path) -> bool {
    match (candidate.canonicalize(), root.canonicalize()) {
        (Ok(candidate), Ok(root)) => candidate.starts_with(root),
        _ => false,
    }
}

fn media_tools_directory(root: &Path, mode: DistributionMode) -> Result<Option<PathBuf>> {
    let configured = env::var_os("H3_STUDIO_FFMPEG_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("tools/ffmpeg"));
    if mode.strict_runtime() && !path_is_within(&configured, root) {
        bail!("release FFmpeg override must remain inside the application resources")
    }
    let complete = configured.join("ffmpeg.exe").is_file()
        && configured.join("ffprobe.exe").is_file();
    if complete {
        return Ok(Some(configured));
    }
    if mode.strict_runtime() {
        bail!(
            "the bundled FFmpeg runtime is incomplete: {}. Release builds never use system FFmpeg",
            configured.display()
        )
    }
    Ok(None)
}

fn add_unique_path(paths: &mut Vec<PathBuf>, candidate: PathBuf) {
    let key = candidate.to_string_lossy().to_ascii_lowercase();
    if !paths
        .iter()
        .any(|path| path.to_string_lossy().to_ascii_lowercase() == key)
    {
        paths.push(candidate);
    }
}

fn storage_layout(app: &tauri::App, root: &Path, mode: DistributionMode) -> Result<StorageLayout> {
    let data_root = if let Some(configured) = env::var_os("H3_STUDIO_DATA_DIR") {
        PathBuf::from(configured)
    } else {
        match mode {
            DistributionMode::Development | DistributionMode::Portable => root.join("data"),
            DistributionMode::Installed => app
                .path()
                .local_data_dir()
                .context("Windows local application data directory is unavailable")?
                .join("MiniMax H3 Studio"),
        }
    };
    let library_root = if let Some(configured) = env::var_os("H3_STUDIO_LIBRARY_DIR") {
        PathBuf::from(configured)
    } else {
        match mode {
            DistributionMode::Development | DistributionMode::Portable => data_root.join("library"),
            DistributionMode::Installed => app
                .path()
                .video_dir()
                .context("Windows Videos directory is unavailable")?
                .join("MiniMax H3 Studio")
                .join("Library"),
        }
    };
    let mut model_roots = vec![data_root.join("models")];
    if let Some(configured) = env::var_os("H3_MODEL_ROOTS") {
        for path in env::split_paths(&configured) {
            add_unique_path(&mut model_roots, path);
        }
    }
    for directory in [
        data_root.join("state"),
        data_root.join("config"),
        data_root.join("cache"),
        data_root.join("logs"),
        data_root.join("backups"),
        data_root.join("crash-reports"),
        data_root.join("models"),
        library_root.join("projects"),
    ] {
        fs::create_dir_all(directory)?;
    }
    Ok(StorageLayout {
        data_root,
        library_root,
        model_roots,
    })
}

fn reserve_port() -> Result<u16> {
    let listener = TcpListener::bind(("127.0.0.1", 0))?;
    Ok(listener.local_addr()?.port())
}

fn launch_backend(
    root: &Path,
    mode: DistributionMode,
    storage: &StorageLayout,
    launcher: Option<&LauncherGuard>,
) -> Result<LaunchedBackend> {
    let port = reserve_port()?;
    let token: String = rand::rng()
        .sample_iter(&Alphanumeric)
        .take(64)
        .map(char::from)
        .collect();
    let log_dir = storage.data_root.join("logs");
    fs::create_dir_all(&log_dir)?;

    let stdout = File::create(log_dir.join("backend.stdout.log"))?;
    let stderr = File::create(log_dir.join("backend.stderr.log"))?;
    let backend_dir = root.join("backend");
    let engine_dir = root.join("engine");
    if !backend_dir.is_dir() || !engine_dir.is_dir() {
        bail!("the bundled backend or engine source directory is missing from {}", root.display())
    }
    let mut python_paths = vec![backend_dir.clone(), engine_dir.clone()];
    if let Some(extra_paths) = env::var_os("H3_STUDIO_EXTRA_PYTHONPATH") {
        python_paths.extend(env::split_paths(&extra_paths));
    }
    let mut development_site_packages = None;
    if mode == DistributionMode::Development {
        let candidate = root.join(".venv-h3/Lib/site-packages");
        if candidate.is_dir() && !python_paths.contains(&candidate) {
            development_site_packages = Some(candidate);
        }
    }
    let python_path = env::join_paths(&python_paths)?;
    let model_roots = env::join_paths(&storage.model_roots)?;
    let bootstrap = concat!(
        "import os,runpy,sys; ",
        "sys.path[:0]=[p for p in sys.argv[1].split(os.pathsep) if p]; ",
        "dev=os.getenv('H3_STUDIO_DEV_SITE_PACKAGES'); ",
        "sys.path.append(dev) if dev and dev not in sys.path else None; ",
        "sys.argv=['h3studio_backend',*sys.argv[2:]]; ",
        "runpy.run_module('h3studio_backend',run_name='__main__')"
    );

    let python = python_command(root, mode)?;
    let media_tools = media_tools_directory(root, mode)?;
    let prompt_template = {
        let source = root.join("config/prompts/templates/full-reference-rewrite.txt");
        if source.is_file() {
            source
        } else {
            // Packaged portable builds keep the runtime copy at the package root.
            root.join("prompt-template.md")
        }
    };
    let mut command = Command::new(python);
    if let Some(path) = development_site_packages {
        command.env("H3_STUDIO_DEV_SITE_PACKAGES", path);
    }
    command
        .arg("-c")
        .arg(bootstrap)
        .arg(&python_path)
        .arg("--port")
        .arg(port.to_string())
        .current_dir(&backend_dir)
        .env("PYTHONPATH", python_path)
        .env("PYTHONNOUSERSITE", "1")
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("H3_STUDIO_HOST", "127.0.0.1")
        .env("H3_STUDIO_PORT", port.to_string())
        .env("H3_STUDIO_TOKEN", &token)
        .env("H3_STUDIO_ROOT", root)
        .env("H3_STUDIO_DISTRIBUTION", mode.as_str())
        .env("H3_STORAGE_MODE", mode.as_str())
        .env(
            "H3_STUDIO_RELEASE_STRICT",
            if mode.strict_runtime() { "1" } else { "0" },
        )
        .env("H3_STUDIO_DATA_DIR", &storage.data_root)
        .env("H3_STUDIO_LIBRARY_DIR", &storage.library_root)
        .env("H3_LIBRARY_DIR", &storage.library_root)
        .env("H3_MODEL_ROOTS", model_roots)
        .env("H3_PROMPT_TEMPLATE", prompt_template)
        .env(
            "H3_OFFICIAL_PROMPT_SKILL",
            root.join("config/prompts/official/minimax-h3"),
        )
        .env("H3_ENGINE_MODULE", "h3_engine")
        .stdout(Stdio::from(stdout))
        .stderr(Stdio::from(stderr));
    #[cfg(windows)]
    command.creation_flags(CREATE_NO_WINDOW);
    if let Some(directory) = media_tools {
        let inherited = env::var_os("PATH").unwrap_or_default();
        let combined = env::join_paths(
            std::iter::once(directory.clone()).chain(env::split_paths(&inherited)),
        )?;
        command
            .env("H3_STUDIO_FFMPEG_DIR", &directory)
            .env("PATH", combined);
    }
    let mut child = command
        .spawn()
        .context("failed to start the H3 Studio Python backend")?;

    #[cfg(windows)]
    let backend_job = match attach_kill_on_close_job(&child) {
        Ok(job) => Some(job),
        Err(error) if mode.strict_runtime() => {
            let _ = child.kill();
            let _ = child.wait();
            bail!("failed to secure the backend process lifetime: {error}")
        }
        Err(_) => None,
    };

    for _ in 0..300 {
        if let Some(launcher) = launcher {
            if !launcher_is_running(launcher)? {
                let _ = child.kill();
                let _ = child.wait();
                bail!("portable launcher closed during backend startup")
            }
        }
        if let Some(status) = child.try_wait()? {
            bail!("H3 Studio backend exited during startup with {status}");
        }
        if TcpStream::connect(("127.0.0.1", port)).is_ok() {
            let info = BackendInfo {
                api_base: format!("http://127.0.0.1:{port}"),
                token,
            };
            return Ok(LaunchedBackend {
                backend: info,
                child,
                #[cfg(windows)]
                backend_job,
            });
        }
        thread::sleep(Duration::from_millis(100));
    }
    let _ = child.kill();
    bail!("H3 Studio backend did not become ready within 30 seconds")
}

fn main() {
    #[cfg(windows)]
    match relaunch_portable_through_launcher() {
        Ok(true) => return,
        Ok(false) => {}
        Err(error) => {
            show_startup_error(&error.to_string());
            return;
        }
    }

    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .on_window_event(|window, event| match event {
            WindowEvent::CloseRequested { api, .. } => {
                api.prevent_close();
                window.app_handle().exit(0);
            }
            WindowEvent::Destroyed => window.app_handle().exit(0),
            _ => {}
        })
        .setup(|app| {
            let mode = DistributionMode::detect();
            let root = workspace_root(app, mode)?;
            let storage = storage_layout(app, &root, mode)?;
            env::set_var("H3_STUDIO_DATA_DIR", &storage.data_root);
            let launcher = launcher_process_handle(mode)?;
            let launched = launch_backend(&root, mode, &storage, launcher.as_ref())?;
            let bootstrap = serde_json::to_string(&launched.backend)?;
            let initialization_script = format!(
                "Object.defineProperty(window, '__H3_BOOTSTRAP__', {{ value: {bootstrap}, writable: false }});"
            );

            let window = WebviewWindowBuilder::new(app, "main", WebviewUrl::App("index.html".into()))
                .title("MiniMax H3 Studio")
                .inner_size(1440.0, 900.0)
                .min_inner_size(1080.0, 700.0)
                .resizable(true)
                .initialization_script(&initialization_script)
                .build()?;
            #[cfg(windows)]
            {
                apply_windows_icons(&window)?;
                let icon_window = window.clone();
                window.on_window_event(move |event| {
                    if matches!(event, WindowEvent::ScaleFactorChanged { .. }) {
                        let _ = apply_windows_icons(&icon_window);
                    }
                });
            }
            app.manage(BackendProcess {
                child: Mutex::new(Some(launched.child)),
                #[cfg(windows)]
                _job: launched.backend_job,
            });
            if let Some(launcher) = launcher {
                let app_handle = app.handle().clone();
                thread::spawn(move || {
                    let _ = wait_for_launcher_exit(&launcher);
                    app_handle.exit(0);
                });
            }
            Ok(())
        })
        .build(tauri::generate_context!());

    let app = match app {
        Ok(app) => app,
        Err(error) => {
            show_startup_error(&error.to_string());
            return;
        }
    };

    app.run(|handle, event| {
        if matches!(event, tauri::RunEvent::Exit | tauri::RunEvent::ExitRequested { .. }) {
            if let Some(state) = handle.try_state::<BackendProcess>() {
                if let Ok(mut process) = state.child.lock() {
                    if let Some(mut child) = process.take() {
                        let _ = child.kill();
                        let _ = child.wait();
                    }
                }
            }
        }
    });
}
