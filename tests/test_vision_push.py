"""The remote vision feed: the gateway pushes frames to a vision service on a GPU host (listen mode) because the
gateway itself stays loopback-only. Covers the vision side's receiver and the gateway's push loop talking over a
real WebSocket with the shared service token."""
import ast
import asyncio
import importlib.util
import json
import logging
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_vlm():
    spec = importlib.util.spec_from_file_location("vlm_service_push", ROOT / "vision" / "vlm_service.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def gateway_push_pieces():
    source = (ROOT / "speech" / "api.py").read_text(encoding="utf-8")
    nodes = [n for n in ast.parse(source).body
             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in ("_vlm_push_loop", "_vision_queue_put")]
    assert len(nodes) == 2
    return compile(ast.Module(nodes, type_ignores=[]), "<gateway-push>", "exec")


class FakeSocket:
    def __init__(self, messages):
        self.messages = list(messages)
        self.accepted = False

    async def accept(self):
        self.accepted = True

    async def receive(self):
        return self.messages.pop(0)


class VisionListenModeTests(unittest.IsolatedAsyncioTestCase):
    async def test_serve_feed_takes_prompts_and_frames_from_the_gateway(self):
        vlm = load_vlm()
        state = vlm.State()
        feed = vlm.FeedSubscriber(state, "ws://127.0.0.1:1/ws/vlm_feed")
        feed.decode = lambda raw, source: (source, raw)
        socket = FakeSocket([
            {"type": "websocket.receive", "text": json.dumps({"type": "prompt_update", "prompt": "look here"})},
            {"type": "websocket.receive", "text": json.dumps({"type": "frame", "source": "screen"})},
            {"type": "websocket.receive", "bytes": b"jpeg"},
            {"type": "websocket.disconnect"},
        ])
        await vlm.serve_feed(socket, feed, state)
        self.assertTrue(socket.accepted)
        self.assertEqual(state.prompts["camera"], "look here")
        self.assertEqual(feed.get_frame_np("camera"), None)
        self.assertEqual(feed.get_frame_np("screen"), ("screen", b"jpeg"))
        self.assertEqual(state.frames_seen, 1)
        self.assertFalse(state.feed_connected)

    def test_listen_mode_requires_a_service_token(self):
        text = (ROOT / "vision" / "vlm_service.py").read_text(encoding="utf-8")
        self.assertIn('if args.feed_mode == "listen" and not service_token:', text)
        self.assertIn('parser.add_argument("--feed-mode", choices=("connect", "listen")', text)
        self.assertIn('@app.websocket("/ws/feed")', text)


class GatewayPushTests(unittest.IsolatedAsyncioTestCase):
    async def test_push_loop_connects_with_the_token_and_sends_prompt_and_frame(self):
        from aiohttp import web

        received = []
        token_seen = []

        async def feed(request):
            token_seen.append(request.headers.get("X-Amika-Service-Token"))
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            async for msg in ws:
                received.append(msg.data)
                if len(received) >= 3:
                    break
            await ws.close()
            return ws

        app = web.Application()
        app.router.add_get("/ws/feed", feed)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]

        subscribers = []
        namespace = {
            "asyncio": asyncio, "aiohttp": __import__("aiohttp"), "logger": logging.getLogger("test"),
            "VLM_FEED_WS": f"ws://127.0.0.1:{port}/ws/feed",
            "SERVICE_TOKEN": "svc-token", "TOKEN_HEADER": "X-Amika-Service-Token",
            "VISION_SOURCES": ("camera", "screen"),
            "_vlm_subscribers": subscribers,
            "_vision_prompt_message": lambda: json.dumps({"type": "prompt_update", "prompt": "hi"}),
        }
        exec(gateway_push_pieces(), namespace)
        task = asyncio.create_task(namespace["_vlm_push_loop"]())
        try:
            for _ in range(100):
                if subscribers:
                    break
                await asyncio.sleep(0.02)
            self.assertTrue(subscribers, "push loop never registered a subscriber")
            queue = subscribers[0][1]
            namespace["_vision_queue_put"](queue, ('{"type": "frame", "source": "screen"}', b"jpeg-bytes"))
            for _ in range(100):
                if len(received) >= 3:
                    break
                await asyncio.sleep(0.02)
            self.assertEqual(token_seen[0], "svc-token")
            self.assertEqual(json.loads(received[0])["prompt"], "hi")
            self.assertEqual(json.loads(received[1]), {"type": "frame", "source": "screen"})
            self.assertEqual(received[2], b"jpeg-bytes")
        finally:
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            await runner.cleanup()
        self.assertEqual(subscribers, [])
