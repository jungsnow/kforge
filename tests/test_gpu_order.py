"""HIP device order -> sysfs device directory (the idle gate reads busy % and memory there)."""
import pytest

from kforge.node import gpu


def _node(kfd, n, simd, uid, minor=None):
    d = kfd / str(n)
    d.mkdir(parents=True)
    lines = [f"simd_count {simd}", f"unique_id {uid}"] + ([f"drm_render_minor {minor}"] if minor is not None else [])
    (d / "properties").write_text("\n".join(lines) + "\n")


def _card(drm, name, uid_hex, minor=None):
    dev = drm / name / "device"
    dev.mkdir(parents=True)
    (dev / "unique_id").write_text(uid_hex + "\n")
    if minor is not None:
        (drm / f"renderD{minor}").mkdir()
        (drm / f"renderD{minor}" / "device").symlink_to(dev)
    return dev


@pytest.fixture
def sysfs(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu, "KFD", tmp_path / "kfd")
    monkeypatch.setattr(gpu, "DRM", tmp_path / "drm")
    (tmp_path / "kfd").mkdir()
    (tmp_path / "drm").mkdir()
    return tmp_path / "kfd", tmp_path / "drm"


def test_devices_come_in_kfd_node_order_by_unique_id(sysfs):
    kfd, drm = sysfs
    _node(kfd, 0, 0, 0)                                   # the CPU node
    _node(kfd, 1, 1024, 0xbb)
    _node(kfd, 2, 1024, 0xaa)
    a, b = _card(drm, "card1", "aa"), _card(drm, "card2", "bb")
    assert gpu._hip_order() == [b, a]


def test_the_render_minor_links_a_node_whose_unique_id_matches_no_card(sysfs):
    """g28: the KFD node's unique_id is not the DRM card's, and the node names its render minor."""
    kfd, drm = sysfs
    _node(kfd, 2, 1216, 6420163755996442577, minor=128)
    _node(kfd, 3, 1216, 111, minor=136)
    _card(drm, "card1", "4da514e7558f1fb7", minor=128)
    _card(drm, "card9", "0123456789abcdef", minor=136)
    order = gpu._hip_order()
    assert [d.resolve().parent.name for d in order] == ["card1", "card9"]


def test_a_node_with_no_link_stays_unknown_so_the_gate_fails_closed(sysfs):
    kfd, drm = sysfs
    _node(kfd, 2, 1216, 5, minor=200)                     # no renderD200
    _node(kfd, 3, 1216, 6)                                # no minor at all
    _card(drm, "card1", "ff", minor=128)
    assert gpu._hip_order() == [None, None]
    assert gpu.state(0)["busy"] is None and not gpu.idle(gpu.state(0))


def test_a_gpu_the_container_may_not_open_is_not_a_hip_device(sysfs):
    """A container that gets one render node only (mi355-b, 2026-11-25): the kernel refuses to show the other GPUs'
    properties, and the runtime numbers the visible GPU 0."""
    import os
    kfd, drm = sysfs
    _node(kfd, 2, 1024, 0xaa, minor=128)
    _node(kfd, 3, 1024, 0xbb, minor=136)
    hidden = kfd / "2" / "properties"
    os.chmod(hidden, 0)
    try:
        if os.access(hidden, os.R_OK):                 # root reads anything: nothing to test
            pytest.skip("running as a user that ignores file modes")
        b = _card(drm, "card9", "bb", minor=136)
        assert gpu._hip_order() == [b]
    finally:
        os.chmod(hidden, 0o644)
