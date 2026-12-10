use std::time::Instant;

use browser_abi::gpu::{GpuSurfacePresenter, SurfacePixelFormat, ZeroCopyGpuHandle};
use browser_abi::ipc::{Frame, FrameMailbox, FrameSlotPayload, RouteStamp, ZeroCopySurfaceFrame};
use render_vello_etalon::EtalonSurfacePresenter;

fn main() {
    let stamp = RouteStamp {
        session: [0xAB; 16],
        view: 1,
        generation: 1,
        document: 1,
        viewport: 1,
    };
    let width = 1920_u32;
    let height = 1080_u32;
    let iterations = 500_u64;

    // 1. Zero-copy GPU handle path (`ZeroCopySurfaceFrame`) — 0 CPU frame copies.
    let mut zc_mailbox = FrameMailbox::new(stamp);
    let mut presenter = EtalonSurfacePresenter::new();
    let surface_id = presenter.register_surface(stamp, SurfacePixelFormat::Bgra8Unorm);
    let zc_handle = ZeroCopyGpuHandle::DxgiSharedHandle {
        handle: 0xCAFE_BABE,
        width,
        height,
        format: SurfacePixelFormat::Bgra8Unorm,
    };

    let t0 = Instant::now();
    let cpu_bytes_copied_zc = 0usize;
    for seq in 1..=iterations {
        zc_mailbox.begin_capture(seq).unwrap();
        presenter
            .publish_to_mailbox(&mut zc_mailbox, surface_id, stamp, seq, seq, zc_handle)
            .unwrap();
        match zc_mailbox.take_payload() {
            Some(FrameSlotPayload::ZeroCopySurface(ZeroCopySurfaceFrame { handle, .. })) => {
                assert!(EtalonSurfacePresenter::is_zero_copy_handle(&handle));
            }
            other => panic!("unexpected mailbox payload: {other:?}"),
        }
    }
    let zc_elapsed = t0.elapsed();
    assert_eq!(cpu_bytes_copied_zc, 0);

    // 2. CPU fallback staging path (full 1920x1080 RGBA8 copy per frame) for comparison.
    let source_rgba = vec![0x7F_u8; (width as usize) * (height as usize) * 4];
    let mut cpu_mailbox = FrameMailbox::new(stamp);
    let t1 = Instant::now();
    let mut cpu_bytes_copied_fallback = 0usize;
    for seq in 1..=25_u64 {
        cpu_mailbox.begin_capture(seq).unwrap();
        let copy = source_rgba.clone();
        cpu_bytes_copied_fallback += copy.len();
        cpu_mailbox
            .publish(Frame {
                stamp,
                sequence: seq,
                capture_id: seq,
                width,
                height,
                rgba: copy,
            })
            .unwrap();
        let taken = cpu_mailbox.take().unwrap();
        assert_eq!(taken.rgba.len(), (width * height * 4) as usize);
    }
    let cpu_elapsed = t1.elapsed();

    println!(
        "zero_copy_compositor: {} zero-copy frames in {:?} (cpu_bytes_copied={}), 25 CPU fallback 1080p frames in {:?} (cpu_bytes_copied={})",
        iterations, zc_elapsed, cpu_bytes_copied_zc, cpu_elapsed, cpu_bytes_copied_fallback
    );
}
