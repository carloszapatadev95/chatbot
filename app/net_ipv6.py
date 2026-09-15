"""Preferencia IPv6 para hosts cuyo egress IPv4 está bloqueado.

Groq (Cloudflare) responde 403 al egress IPv4 de esta red (WARP) y 200 por
IPv6 (ver caveat Groq en AGENTS.md). El resolver devuelve las direcciones IPv4
antes que las AAAA, así que httpx (y la SDK openai que lo usa por debajo) se
conectan primero por IPv4 y reciben 403.

`install()` reordena `socket.getaddrinfo` para que los hosts registrados
devuelvan primero sus direcciones IPv6; el resto no se toca. Si un host no
tiene AAAA, se cae al orden original (IPv4)."""

import socket

_IPV6_FIRST_HOSTS = {"api.groq.com"}


def reorder(host, results):
    if isinstance(host, str) and host.lower() in _IPV6_FIRST_HOSTS:
        v6 = [r for r in results if r[0] == socket.AF_INET6]
        others = [r for r in results if r[0] != socket.AF_INET6]
        return v6 + others
    return results


_orig_getaddrinfo = socket.getaddrinfo


def _getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    return reorder(host, _orig_getaddrinfo(host, port, family, type, proto, flags))


def install():
    socket.getaddrinfo = _getaddrinfo


install()