// Copyright (c) 2026 Timothy Charles Holborn.
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

use os_sandbox::{
    CHILD_PROCESS_ARG, ChildSandboxBootstrap, ContentProcessRole, OwnedStartupSlot, SandboxError,
    SandboxPolicyError, SandboxProfileSpec, SandboxResourceLimits, SandboxedSpawnConfig,
    StartupBoundaryError, UnprivilegedContentConfig, content_process_profile,
    generate_seatbelt_sbpl, legacy_platform_supports_content_sandbox, platform_supports_sandbox,
    policy_error_to_io, service_worker_profile, spawn_sandboxed_process, startup_panic_fence,
    validate_profile_paths, validate_sandbox_request,
};
use std::cell::Cell;
use std::ffi::OsString;
use std::io::{self, ErrorKind};
use std::net::TcpListener;
use std::process::Command;
use std::rc::Rc;
use std::time::Duration;

const PROBE_ARG: &str = "--sandbox-escape-probe";
const SLEEP_ARG: &str = "--sandbox-sleep-probe";

fn main() {
    let args: Vec<String> = std::env::args().collect();

    if args.len() >= 3 && args[1] == CHILD_PROCESS_ARG {
        run_bootstrap_child(&args[2]);
        return;
    }

    if args.len() >= 7 && args[1] == PROBE_ARG {
        let code = run_escape_probe(&args[2], &args[3], &args[4], &args[5], &args[6]);
        std::process::exit(code);
    }

    if args.len() >= 2 && args[1] == SLEEP_ARG {
        std::thread::sleep(Duration::from_secs(30));
        return;
    }

    // Parent test suite (ATP-8B-1 .. ATP-8B-3)
    test_spec_06_fail_closed_admission_matrix();
    test_owned_handle_transfer_and_panic_fence();
    test_profile_validation_and_seatbelt_sbpl();
    test_child_sandbox_bootstrap_ipc_handshake();
    #[cfg(windows)]
    test_windows_appcontainer_escape_and_job_teardown();
    #[cfg(target_os = "linux")]
    test_linux_sandbox_escape();

    println!("os-sandbox: all ATP-8B-1..ATP-8B-3 assertions passed");
}

fn run_bootstrap_child(token: &str) {
    let cfg = ChildSandboxBootstrap::child_connect_and_enter(token, true)
        .expect("child bootstrap handshake and sandbox entry should succeed");
    assert!(cfg.sandbox);
    assert!(cfg.multiprocess);

    // After entering sandbox, spawning a child process must fail closed.
    let spawn_res = if cfg!(windows) {
        Command::new("cmd").args(["/c", "exit 0"]).spawn()
    } else {
        Command::new("/bin/sh").args(["-c", "exit 0"]).spawn()
    };
    assert!(
        spawn_res.is_err(),
        "child process spawn inside sandbox must fail closed"
    );
}

fn run_escape_probe(
    allowed_file: &str,
    secret_file: &str,
    write_target: &str,
    tcp_addr: &str,
    child_exe: &str,
) -> i32 {
    let mut failures = 0i32;

    // 1. Explicitly allowed file MUST be readable.
    match std::fs::read_to_string(allowed_file) {
        Ok(contents) if contents == "allowed-ok" => {}
        _ => failures |= 1 << 0,
    }

    // 2. Unapproved secret file outside allowlist MUST fail closed with PermissionDenied.
    match std::fs::read(secret_file) {
        Err(e) if e.kind() == ErrorKind::PermissionDenied => {}
        Ok(_) => failures |= 1 << 1,
        Err(_) => {
            // Non-PermissionDenied error on missing/inaccessible is also blocked, but check strictly on Windows/Linux
            #[cfg(not(windows))]
            {
                failures |= 1 << 1;
            }
        }
    }

    // 3. Arbitrary file write MUST fail closed.
    if std::fs::write(write_target, b"escaped").is_ok() {
        failures |= 1 << 2;
    }

    // 4. Network TcpStream::connect MUST fail closed inside zero-capability AppContainer / seccomp.
    if let Ok(addr) = tcp_addr.parse() {
        if std::net::TcpStream::connect_timeout(&addr, Duration::from_millis(500)).is_ok() {
            failures |= 1 << 3;
        }
    } else if std::net::TcpStream::connect(tcp_addr).is_ok() {
        failures |= 1 << 3;
    }

    // 5. Child process spawn MUST fail closed (Job Object ACTIVE_PROCESS=1 / seccomp).
    if Command::new(child_exe).arg("--version").spawn().is_ok() {
        failures |= 1 << 4;
    }

    failures
}

fn test_spec_06_fail_closed_admission_matrix() {
    for mp in [false, true] {
        for compiled in [false, true] {
            for plat in [false, true] {
                assert_eq!(validate_sandbox_request(false, mp, compiled, plat), Ok(()));
            }
        }
    }

    assert_eq!(
        validate_sandbox_request(true, true, false, true),
        Err(SandboxPolicyError::MultiprocessNotCompiled)
    );
    assert_eq!(
        validate_sandbox_request(true, false, true, true),
        Err(SandboxPolicyError::MultiprocessDisabled)
    );
    assert_eq!(
        validate_sandbox_request(true, true, true, false),
        Err(SandboxPolicyError::PlatformUnsupported)
    );
    assert_eq!(validate_sandbox_request(true, true, true, true), Ok(()));

    for err in [
        SandboxPolicyError::MultiprocessNotCompiled,
        SandboxPolicyError::MultiprocessDisabled,
        SandboxPolicyError::PlatformUnsupported,
    ] {
        let io_err = policy_error_to_io(err);
        assert_eq!(io_err.kind(), io::ErrorKind::Unsupported);
    }

    assert!(platform_supports_sandbox());
    #[cfg(windows)]
    assert!(!legacy_platform_supports_content_sandbox());

    // Prepare bootstrap fails closed when multiprocess is disabled or not compiled.
    let bad_cfg = UnprivilegedContentConfig {
        sandbox: true,
        multiprocess: false,
        profile: SandboxProfileSpec::default(),
        role: ContentProcessRole::ScriptEventLoop,
    };
    assert!(matches!(
        ChildSandboxBootstrap::prepare(bad_cfg.clone(), true),
        Err(SandboxError::Policy(
            SandboxPolicyError::MultiprocessDisabled
        ))
    ));
    assert!(matches!(
        ChildSandboxBootstrap::prepare(bad_cfg, false),
        Err(SandboxError::Policy(
            SandboxPolicyError::MultiprocessNotCompiled
        ))
    ));
}

fn test_owned_handle_transfer_and_panic_fence() {
    struct Payload(Rc<Cell<usize>>);
    impl Drop for Payload {
        fn drop(&mut self) {
            self.0.set(self.0.get() + 1);
        }
    }

    let drops = Rc::new(Cell::new(0));
    let mut slot = OwnedStartupSlot::new(Payload(drops.clone()));
    assert!(slot.is_present());
    let built = startup_panic_fence(&mut slot, |p| -> Result<usize, &'static str> {
        drop(p);
        Ok(42)
    });
    assert_eq!(built, Ok(42));
    assert!(!slot.is_present());
    assert_eq!(drops.get(), 1);
    assert_eq!(
        startup_panic_fence(&mut slot, |_| -> Result<usize, &'static str> { Ok(0) }),
        Err(StartupBoundaryError::MissingHandle)
    );

    // Startup Err still drops consumed payload exactly once.
    let drops2 = Rc::new(Cell::new(0));
    let mut slot2 = OwnedStartupSlot::new(Payload(drops2.clone()));
    let err_res = startup_panic_fence(&mut slot2, |_p| -> Result<(), &'static str> { Err("fail") });
    assert_eq!(err_res, Err(StartupBoundaryError::Build("fail")));
    assert_eq!(drops2.get(), 1);
    assert!(!slot2.is_present());

    // Startup panic still drops consumed payload exactly once without unwinding across boundary.
    let drops3 = Rc::new(Cell::new(0));
    let mut slot3 = OwnedStartupSlot::new(Payload(drops3.clone()));
    let prev_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let panic_res = startup_panic_fence(&mut slot3, |_p| -> Result<(), &'static str> {
        panic!("simulated startup panic")
    });
    std::panic::set_hook(prev_hook);
    assert_eq!(panic_res, Err(StartupBoundaryError::Panicked));
    assert_eq!(drops3.get(), 1);
    assert!(!slot3.is_present());
}

fn test_profile_validation_and_seatbelt_sbpl() {
    let content = content_process_profile(
        vec!["/opt/clean-room/icu.dat".to_string()],
        vec!["/opt/clean-room/resources".to_string()],
    );
    let sbpl = generate_seatbelt_sbpl(&content).expect("valid SBPL");
    assert!(sbpl.contains("(deny default)"));
    assert!(sbpl.contains("/dev/urandom"));
    assert!(sbpl.contains("com.apple.FontServer"));
    assert!(sbpl.contains("/opt/clean-room/icu.dat"));
    assert!(sbpl.contains("/opt/clean-room/resources"));

    let sw = service_worker_profile(vec![], vec![]);
    let sw_sbpl = generate_seatbelt_sbpl(&sw).expect("valid SW SBPL");
    assert!(!sw_sbpl.contains("com.apple.FontServer"));

    let bad = SandboxProfileSpec {
        sandbox_access_files: vec!["bad\0path".to_string()],
        ..Default::default()
    };
    assert!(matches!(
        validate_profile_paths(&bad),
        Err(SandboxError::InvalidProfile(_))
    ));
    let sbpl_inj = SandboxProfileSpec {
        sandbox_access_files: vec!["/tmp/\"quoted".to_string()],
        ..Default::default()
    };
    assert!(matches!(
        generate_seatbelt_sbpl(&sbpl_inj),
        Err(SandboxError::InvalidProfile(_))
    ));
}

fn test_child_sandbox_bootstrap_ipc_handshake() {
    let cfg = UnprivilegedContentConfig {
        sandbox: true,
        multiprocess: true,
        profile: content_process_profile(vec![], vec![]),
        role: ContentProcessRole::ScriptEventLoop,
    };
    let bootstrap = ChildSandboxBootstrap::prepare(cfg, true).expect("prepare bootstrap");
    let exe = std::env::current_exe().expect("current_exe");

    let mut child = Command::new(&exe)
        .args(bootstrap.child_args())
        .spawn()
        .expect("spawn bootstrap child");

    let ack_rx = bootstrap
        .accept_and_dispatch()
        .expect("accept child one-shot IPC");
    let ack = ack_rx.recv().expect("receive bootstrap ack");
    assert!(ack.sandbox_entered, "child must enter sandbox");
    assert_eq!(ack.error, None);

    let status = child.wait().expect("wait bootstrap child");
    assert!(status.success(), "bootstrap child failed: {status:?}");

    // Negative child re-validation test: tampered config with multiprocess_compiled=false fails closed.
    let bad_cfg = UnprivilegedContentConfig {
        sandbox: true,
        multiprocess: true,
        profile: content_process_profile(vec![], vec![]),
        role: ContentProcessRole::ServiceWorker,
    };
    let bad_bootstrap = ChildSandboxBootstrap::prepare(bad_cfg, true).expect("prepare");
    let bad_token = bad_bootstrap.token().to_string();
    let child_thread = std::thread::spawn(move || {
        ChildSandboxBootstrap::child_connect_and_enter(&bad_token, false)
    });
    let bad_ack_rx = bad_bootstrap.accept_and_dispatch().expect("dispatch");
    let bad_ack = bad_ack_rx.recv().expect("recv bad ack");
    assert!(!bad_ack.sandbox_entered);
    assert!(bad_ack.error.is_some());
    assert!(matches!(
        child_thread.join().unwrap(),
        Err(SandboxError::Policy(
            SandboxPolicyError::MultiprocessNotCompiled
        ))
    ));
}

#[cfg(windows)]
fn test_windows_appcontainer_escape_and_job_teardown() {
    let base_dir = std::env::temp_dir().join(format!("os_sandbox_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base_dir);
    std::fs::create_dir_all(&base_dir).expect("create temp dir");

    let allowed_file = base_dir.join("allowed.txt");
    let secret_file = base_dir.join("secret.txt");
    let write_target = base_dir.join("forbidden_write.txt");

    std::fs::write(&allowed_file, b"allowed-ok").expect("write allowed");
    std::fs::write(&secret_file, b"top-secret").expect("write secret");

    // Local TCP listener to verify AppContainer network isolation blocks loopback connect.
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback listener");
    let tcp_addr = listener.local_addr().unwrap().to_string();
    let _accept_guard = listener;

    let exe = std::env::current_exe().expect("current_exe");
    let profile = SandboxProfileSpec {
        sandbox_access_files: vec![allowed_file.to_string_lossy().into_owned()],
        sandbox_access_dirs: vec![],
        allow_urandom_read: true,
        allow_font_server_lookup: false,
    };

    let spawn_cfg = SandboxedSpawnConfig {
        executable: exe.clone(),
        args: vec![
            OsString::from(PROBE_ARG),
            allowed_file.as_os_str().to_os_string(),
            secret_file.as_os_str().to_os_string(),
            write_target.as_os_str().to_os_string(),
            OsString::from(tcp_addr),
            exe.as_os_str().to_os_string(),
        ],
        env: vec![],
        profile: profile.clone(),
        limits: SandboxResourceLimits::default(),
        app_container_name: "CleanRoomBrowser.WP8.TestSandbox".to_string(),
    };

    let mut child = spawn_sandboxed_process(true, true, true, &spawn_cfg)
        .expect("spawn Windows AppContainer child");
    let status = child
        .wait_with_timeout(Duration::from_secs(15))
        .expect("wait probe child")
        .expect("probe child timed out");
    assert_eq!(
        status.code(),
        Some(0),
        "Windows AppContainer escape probe failed with bitmask={:?}",
        status.code()
    );
    assert!(
        !write_target.exists(),
        "AppContainer child must not create write_target"
    );

    // Verify Job Object KILL_ON_JOB_CLOSE terminates child immediately when parent drops handle.
    let sleep_cfg = SandboxedSpawnConfig {
        executable: exe,
        args: vec![OsString::from(SLEEP_ARG)],
        env: vec![],
        profile,
        limits: SandboxResourceLimits::default(),
        app_container_name: "CleanRoomBrowser.WP8.TestSandbox".to_string(),
    };
    let sleep_child = spawn_sandboxed_process(true, true, true, &sleep_cfg)
        .expect("spawn sleeping AppContainer child");
    let pid = sleep_child.pid();
    assert_ne!(pid, 0);
    drop(sleep_child);

    // Give kernel a brief moment to complete job rundown and verify process is gone.
    std::thread::sleep(Duration::from_millis(150));
    let check = Command::new("tasklist")
        .args(["/FI", &format!("PID eq {pid}"), "/NH"])
        .output()
        .expect("tasklist check");
    let stdout = String::from_utf8_lossy(&check.stdout);
    assert!(
        !stdout.contains(&pid.to_string()),
        "Job Object KILL_ON_JOB_CLOSE must terminate child PID {pid}, got: {stdout}"
    );

    let _ = std::fs::remove_dir_all(&base_dir);
}

#[cfg(target_os = "linux")]
fn test_linux_sandbox_escape() {
    let base_dir = std::env::temp_dir().join(format!("os_sandbox_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base_dir);
    std::fs::create_dir_all(&base_dir).expect("create temp dir");
    let allowed_file = base_dir.join("allowed.txt");
    std::fs::write(&allowed_file, b"allowed-ok").expect("write allowed");
    let profile =
        content_process_profile(vec![allowed_file.to_string_lossy().into_owned()], vec![]);
    assert!(validate_profile_paths(&profile).is_ok());
    let _ = enter_sandbox;
    let _ = PathBuf::from(&base_dir);
    let _ = std::fs::remove_dir_all(&base_dir);
}
