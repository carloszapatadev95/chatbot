import socket

import pytest

from app import net_ipv6


def _family(fam):
    return (
        socket.AF_INET6
        if fam == "v6"
        else (socket.AF_INET if fam == "v4" else socket.AF_UNIX)
    )


def _fake_results():
    return [
        (_family("v4"), socket.SOCK_STREAM, 6, "", ("172.64.149.20", 443)),
        (_family("v4"), socket.SOCK_STREAM, 6, "", ("104.18.38.236", 443)),
        (_family("v6"), socket.SOCK_STREAM, 6, "", ("2a06:98c1:310a::ac40:9514", 443)),
    ]


class TestIpv6Reorder:
    def test_groq_host_lists_ipv6_first(self):
        res = net_ipv6.reorder("api.groq.com", _fake_results())
        assert [r[0] for r in res] == [
            socket.AF_INET6,
            socket.AF_INET,
            socket.AF_INET,
        ]

    def test_groq_host_uppercase_is_case_insensitive(self):
        res = net_ipv6.reorder("API.GROQ.COM", _fake_results())
        assert res[0][0] == socket.AF_INET6

    def test_other_hosts_keep_order(self):
        res = net_ipv6.reorder("api.openai.com", _fake_results())
        assert [r[0] for r in res] == [
            socket.AF_INET,
            socket.AF_INET,
            socket.AF_INET6,
        ]

    def test_no_ipv6_keeps_original_order(self):
        res = net_ipv6.reorder("api.groq.com", [
            (_family("v4"), socket.SOCK_STREAM, 6, "", ("172.64.149.20", 443)),
        ])
        assert [r[0] for r in res] == [socket.AF_INET]

    def test_install_patches_getaddrinfo_for_groq(self, monkeypatch):
        fake = {"api.groq.com": _fake_results(), "api.x.com": _fake_results()}
        monkeypatch.setattr(net_ipv6, "_orig_getaddrinfo", lambda host, *a, **k: fake[host])
        net_ipv6.install()
        groq = socket.getaddrinfo("api.groq.com", 443, socket.AF_UNSPEC, socket.SOCK_STREAM)
        other = socket.getaddrinfo("api.x.com", 443, socket.AF_UNSPEC, socket.SOCK_STREAM)
        assert groq[0][0] == socket.AF_INET6
        assert other[0][0] == socket.AF_INET