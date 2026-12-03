"""Who may connect: this computer only, or other computers too.

The server always listens on every network interface (launch.py binds 0.0.0.0),
and this check decides on each request, from the "network" setting. Changing
the setting therefore takes effect at once, without restarting the server:
in "local" mode, a request from another computer gets a 403 before reaching
the application.
"""
import ipaddress
import os
import socket

from . import settings

# Set by launch.py: what the server was started listening on. A server started
# another way (uvicorn --host 127.0.0.1) cannot be reached from outside.
BIND = os.environ.get("MODELS_CREATOR_BIND", "")


def listens_on_all() -> bool:
    return BIND in ("0.0.0.0", "::")


def is_local(host) -> bool:
    if not host:  # no peer address (Unix socket, test client): the same computer
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


def lan_addresses() -> list:
    """IPv4 addresses other computers can use to reach this one."""
    ips = set()
    try:  # the address of the default route; a UDP connect sends nothing
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            ips.add(s.getsockname()[0])
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    return sorted(ip for ip in ips if not ipaddress.ip_address(ip).is_loopback)


REFUSED = (b"Models creator only accepts connections from the computer it runs on. "
           b"To open it to other computers: Settings > Network, on that computer.")


class AccessCheck:
    """ASGI middleware: refuses other computers while the setting is "local"."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] in ("http", "websocket") and settings.network() != "open":
            client = scope.get("client")
            if not is_local(client[0] if client else None):
                if scope["type"] == "websocket":
                    await send({"type": "websocket.close", "code": 1008})
                    return
                await send({"type": "http.response.start", "status": 403,
                            "headers": [(b"content-type", b"text/plain; charset=utf-8"),
                                        (b"content-length", str(len(REFUSED)).encode())]})
                await send({"type": "http.response.body", "body": REFUSED})
                return
        await self.app(scope, receive, send)
