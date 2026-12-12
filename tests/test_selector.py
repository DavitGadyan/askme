from yoda.hardware import GPU, HardwareProfile
from yoda.models.catalog import get_model, load_catalog
from yoda.models.selector import select, suggest


def hw(ram=16, gpus=(), os_="linux", arch="x86_64", apple=False):
    return HardwareProfile(os=os_, arch=arch, cpu_cores=8, ram_gb=ram, ram_available_gb=ram * 0.7,
                           disk_free_gb=100, gpus=list(gpus), apple_silicon=apple)


def test_nvidia_linux_uses_vllm_qwen7b():
    p = select(hw(gpus=[GPU("RTX 4090", 16, "nvidia")]))
    assert p.runtime == "vllm" and p.model.id == "qwen2.5-7b" and p.device == "gpu"


def test_nvidia_windows_uses_ollama_qwen7b():
    p = select(hw(gpus=[GPU("RTX 3060", 12, "nvidia")], os_="windows"))
    assert p.runtime == "ollama" and p.model.id == "qwen2.5-7b"


def test_small_gpu():
    assert select(hw(gpus=[GPU("GTX 1650", 4, "nvidia")])).model.id == "qwen2.5-3b"


def test_cpu_sizes_by_ram():
    assert select(hw(ram=32)).model.id == "qwen2.5-3b"
    assert select(hw(ram=8)).model.id == "qwen2.5-1.5b"
    assert select(hw(ram=4)).model.id == "qwen2.5-0.5b"
    assert select(hw(ram=8)).agent_mode == "fast"
    assert all(select(hw(ram=r)).runtime == "ollama" for r in (4, 8, 32))


def test_apple():
    p = select(hw(ram=16, os_="darwin", arch="arm64", apple=True, gpus=[GPU("Apple", 12, "apple")]))
    assert p.runtime == "ollama" and p.model.id == "qwen2.5-7b"


def test_suggest_tags_lighter_and_recommended():
    out = suggest(hw(ram=16))
    tags = {s.tag: s.model.id for s in out if s.tag}
    assert tags["recommended"] == "qwen2.5-3b"
    assert tags["lighter"] == "qwen2.5-1.5b"
    too_big = [s for s in suggest(hw(ram=4)) if s.fit == "too big"]
    assert any(s.model.id == "qwen2.5-14b" for s in too_big)


def test_catalog_lookup_by_tag():
    assert get_model("qwen2.5:3b").id == "qwen2.5-3b"
    assert len(load_catalog()) >= 6


def test_vllm_adopts_existing_server(monkeypatch):
    import httpx

    from yoda.models.runtime.vllm import VLLMRuntime

    class R:
        def __init__(self, data):
            self._d = data

        def json(self):
            return self._d

    def fake_get(url, timeout=0):
        if ":8017/" in url:
            return R({"data": [{"id": "qwen7b", "root": "Qwen/Qwen2.5-7B-Instruct-AWQ"}]})
        raise httpx.ConnectError("no")

    monkeypatch.setattr(httpx, "get", fake_get)
    rt = VLLMRuntime()
    assert rt.adopt_existing(get_model("qwen2.5-7b"))
    assert rt.base_url == "http://127.0.0.1:8017/v1" and rt.served_name(get_model("qwen2.5-7b")) == "qwen7b"
    assert not VLLMRuntime().adopt_existing(get_model("qwen2.5-3b"))
