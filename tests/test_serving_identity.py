import httpx
import pytest

from agentenv_zeroad.train.config import ServerConfig
from agentenv_zeroad.train.serving import Fleet

pytestmark = pytest.mark.anyio


async def test_failed_unload_cannot_serve_another_runs_same_version():
    state = {"root": "/train/old/adapters/v51", "refuse_unload": True}
    cfg = ServerConfig(urls=("http://vllm:8000",), adapter_dir="/train/new/adapters")

    def handle(request):
        if request.url.path == "/health":
            return httpx.Response(200)
        if request.url.path == "/v1/models":
            adapters = [] if state["root"] is None else [{"id": "local/policy-v51", "root": state["root"]}]
            return httpx.Response(200, json={"data": [{"id": "local/qwen-base"}, *adapters]})
        if request.url.path == "/v1/unload_lora_adapter":
            if state["refuse_unload"]:
                return httpx.Response(500, text="temporary failure")
            state["root"] = None
            return httpx.Response(200)
        if request.url.path == "/v1/load_lora_adapter":
            if state["root"] is not None:
                return httpx.Response(400, text="adapter already loaded")
            state["root"] = "/train/new/adapters/v51"
            return httpx.Response(200)
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        fleet = Fleet(cfg, "test", http)
        await fleet.check()
        await fleet.reconcile({51})
        assert not fleet.serving(51)
        assert fleet.worst_load_failures() == 1
        state["refuse_unload"] = False
        await fleet.check()
        await fleet.reconcile({51})
        assert fleet.serving(51)
        assert state["root"] == "/train/new/adapters/v51"
        assert fleet.worst_load_failures() == 0
