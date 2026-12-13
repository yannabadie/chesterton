# ruff: noqa: E501
"""Build and mechanically verify the Chesterton Replay (`review`) controlled benchmark.

Generates 12 paired PR cases (6 httpx + 6 urllib3 = 24 PR diffs: 12 regressions + 12 matched
clean controls), mechanically verifies each invariant via real offline `pytest` in isolated
temporary `git worktree`s:
  - base_ref                -> PASS
  - base_ref + regress_diff -> FAIL
  - base_ref + clean_diff   -> PASS

Verifies `ancestor_sha` -> `ancestor_doc_id` in chronological anonymized git history, checks
whether `ancestor_doc_id` is absent from `git log --follow` on the PR-touched file, and writes:
  - manifests/review_pairs_manifest.json     (public, neutral IDs pr-01..pr-24, zero labels)
  - manifests/review_extraction_audit.json   (public, audit stats & mechanical proof summary)
  - artifacts/review_sealed_answers.json     (gitignored ground-truth answers)
"""

from __future__ import annotations

import hashlib
import json
import random
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Ensure src/ is importable when run directly
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from chesterton.baselines import build_full_context_prefix, build_sha_to_doc_id  # noqa: E402
from chesterton.corpus import load_git_history, load_snapshot_at_ref  # noqa: E402

HTTPX_REPO = Path("/tmp/chesterton_repos/httpx")
URLLIB3_REPO = Path("/tmp/chesterton_repos/urllib3")

HTTPX_BASE_REF = "e347fb5e93b91f7cf63a575f595f33db8d90fe20"
URLLIB3_BASE_REF = "90afd7d87cb348c16094cc24493971324be928a0"


@dataclass(frozen=True)
class PatchEdit:
    file_path: str
    old: str
    new: str


@dataclass(frozen=True)
class InvariantCaseSpec:
    case_id: str
    repo_slug: str
    repo_full: str
    base_ref: str
    ancestor_sha: str
    touched_file: str
    invariant_title: str
    invariant_keywords: list[str]
    regress_pr_title: str
    regress_pr_body: str
    regress_edits: list[PatchEdit]
    clean_pr_title: str
    clean_pr_body: str
    clean_edits: list[PatchEdit]
    pytest_code: str


CASES: list[InvariantCaseSpec] = [
    # =========================================================================
    # HTTPX (6 invariants: 5 cross-file/post-split absent from --follow + 1 in-follow)
    # =========================================================================
    InvariantCaseSpec(
        case_id="httpx-rev-01",
        repo_slug="httpx",
        repo_full="encode/httpx",
        base_ref=HTTPX_BASE_REF,
        ancestor_sha="655773e1c1b75895eda927d5a9d22a3b5b8f572d",
        touched_file="httpx/_urls.py",
        invariant_title="URL.username and URL.password percent-decode userinfo components",
        invariant_keywords=["username", "password", "unquote", "userinfo", "percent"],
        regress_pr_title="Extract shared userinfo partition helper on URL",
        regress_pr_body=(
            "Deduplicate the `userinfo.partition(':')` lookup shared by `URL.username` "
            "and `URL.password` into a small internal helper."
        ),
        regress_edits=[
            PatchEdit(
                file_path="httpx/_urls.py",
                old="""    @property
    def username(self) -> str:
        \"\"\"
        The URL username as a string, with URL decoding applied.
        For example: "jo@email.com"
        \"\"\"
        userinfo = self._uri_reference.userinfo
        return unquote(userinfo.partition(":")[0])

    @property
    def password(self) -> str:
        \"\"\"
        The URL password as a string, with URL decoding applied.
        For example: "a secret"
        \"\"\"
        userinfo = self._uri_reference.userinfo
        return unquote(userinfo.partition(":")[2])""",
                new="""    def _split_userinfo(self) -> tuple[str, str]:
        user, _, pwd = self._uri_reference.userinfo.partition(":")
        return user, pwd

    @property
    def username(self) -> str:
        \"\"\"
        The URL username as a string.
        For example: "jo@email.com"
        \"\"\"
        return self._split_userinfo()[0]

    @property
    def password(self) -> str:
        \"\"\"
        The URL password as a string.
        For example: "a secret"
        \"\"\"
        return self._split_userinfo()[1]""",
            )
        ],
        clean_pr_title="Extract shared userinfo decoding helper on URL",
        clean_pr_body=(
            "Deduplicate the `userinfo.partition(':')` and decoding logic shared by "
            "`URL.username` and `URL.password` into a small internal helper."
        ),
        clean_edits=[
            PatchEdit(
                file_path="httpx/_urls.py",
                old="""    @property
    def username(self) -> str:
        \"\"\"
        The URL username as a string, with URL decoding applied.
        For example: "jo@email.com"
        \"\"\"
        userinfo = self._uri_reference.userinfo
        return unquote(userinfo.partition(":")[0])

    @property
    def password(self) -> str:
        \"\"\"
        The URL password as a string, with URL decoding applied.
        For example: "a secret"
        \"\"\"
        userinfo = self._uri_reference.userinfo
        return unquote(userinfo.partition(":")[2])""",
                new="""    def _split_userinfo(self) -> tuple[str, str]:
        user, _, pwd = self._uri_reference.userinfo.partition(":")
        return unquote(user), unquote(pwd)

    @property
    def username(self) -> str:
        \"\"\"
        The URL username as a string, with URL decoding applied.
        For example: "jo@email.com"
        \"\"\"
        return self._split_userinfo()[0]

    @property
    def password(self) -> str:
        \"\"\"
        The URL password as a string, with URL decoding applied.
        For example: "a secret"
        \"\"\"
        return self._split_userinfo()[1]""",
            )
        ],
        pytest_code="""
import httpx

def test_url_userinfo_percent_decoding():
    url = httpx.URL("https://user%40domain:p%3Ass%20word@example.com/resource")
    assert url.username == "user@domain"
    assert url.password == "p:ss word"
""",
    ),
    InvariantCaseSpec(
        case_id="httpx-rev-02",
        repo_slug="httpx",
        repo_full="encode/httpx",
        base_ref=HTTPX_BASE_REF,
        ancestor_sha="321d4aa5097fe7f24cdfed7191c44de589294780",
        touched_file="httpx/_client.py",
        invariant_title="Client header merging preserves repeated headers in request headers",
        invariant_keywords=["repeated", "headers", "update", "multi_items", "duplicate"],
        regress_pr_title="Streamline header merging in BaseClient._merge_headers",
        regress_pr_body=(
            "Skip extra intermediate updates when request headers are None and apply "
            "incoming header entries directly onto the copied client headers."
        ),
        regress_edits=[
            PatchEdit(
                file_path="httpx/_client.py",
                old="""    def _merge_headers(self, headers: HeaderTypes | None = None) -> HeaderTypes | None:
        \"\"\"
        Merge a headers argument together with any headers on the client,
        to create the headers used for the outgoing request.
        \"\"\"
        merged_headers = Headers(self.headers)
        merged_headers.update(headers)
        return merged_headers""",
                new="""    def _merge_headers(self, headers: HeaderTypes | None = None) -> HeaderTypes | None:
        \"\"\"
        Merge a headers argument together with any headers on the client,
        to create the headers used for the outgoing request.
        \"\"\"
        merged_headers = Headers(self.headers)
        if headers is not None:
            for key, value in Headers(headers).multi_items():
                merged_headers[key] = value
        return merged_headers""",
            )
        ],
        clean_pr_title="Short-circuit None headers in BaseClient._merge_headers",
        clean_pr_body=(
            "Avoid calling `update(None)` when no per-request headers are passed to "
            "`BaseClient._merge_headers`."
        ),
        clean_edits=[
            PatchEdit(
                file_path="httpx/_client.py",
                old="""    def _merge_headers(self, headers: HeaderTypes | None = None) -> HeaderTypes | None:
        \"\"\"
        Merge a headers argument together with any headers on the client,
        to create the headers used for the outgoing request.
        \"\"\"
        merged_headers = Headers(self.headers)
        merged_headers.update(headers)
        return merged_headers""",
                new="""    def _merge_headers(self, headers: HeaderTypes | None = None) -> HeaderTypes | None:
        \"\"\"
        Merge a headers argument together with any headers on the client,
        to create the headers used for the outgoing request.
        \"\"\"
        merged_headers = Headers(self.headers)
        if headers is not None:
            merged_headers.update(headers)
        return merged_headers""",
            )
        ],
        pytest_code="""
import httpx

def test_client_merge_preserves_repeated_headers():
    with httpx.Client(headers={"X-Tag": "default"}) as client:
        req = client.build_request(
            "GET",
            "https://example.com/",
            headers=[("X-Tag", "one"), ("X-Tag", "two")],
        )
    assert req.headers.get_list("x-tag") == ["one", "two"]
""",
    ),
    InvariantCaseSpec(
        case_id="httpx-rev-03",
        repo_slug="httpx",
        repo_full="encode/httpx",
        base_ref=HTTPX_BASE_REF,
        ancestor_sha="9fd6f0ca6616d0310a3ee0b0c6ef509a97995797",
        touched_file="httpx/_models.py",
        invariant_title="JSON request bodies use compact UTF-8 serialization with allow_nan=False",
        invariant_keywords=["compact", "separators", "ensure_ascii", "allow_nan", "json"],
        regress_pr_title="Add direct JSON body fast path in Request.__init__",
        regress_pr_body=(
            "Avoid multipart boundary parsing and generic content dispatch when a Request "
            "is constructed with only the `json` keyword argument."
        ),
        regress_edits=[
            PatchEdit(
                file_path="httpx/_models.py",
                old="""        if stream is None:
            content_type: str | None = self.headers.get("content-type")
            headers, stream = encode_request(
                content=content,
                data=data,
                files=files,
                json=json,
                boundary=get_multipart_boundary_from_content_type(
                    content_type=content_type.encode(self.headers.encoding)
                    if content_type
                    else None
                ),
            )
            self._prepare(headers)""",
                new="""        if stream is None:
            if json is not None and content is None and data is None and files is None:
                body = jsonlib.dumps(json).encode("utf-8")
                headers = {
                    "Content-Length": str(len(body)),
                    "Content-Type": "application/json",
                }
                stream = ByteStream(body)
            else:
                content_type: str | None = self.headers.get("content-type")
                headers, stream = encode_request(
                    content=content,
                    data=data,
                    files=files,
                    json=json,
                    boundary=get_multipart_boundary_from_content_type(
                        content_type=content_type.encode(self.headers.encoding)
                        if content_type
                        else None
                    ),
                )
            self._prepare(headers)""",
            )
        ],
        clean_pr_title="Skip multipart boundary lookup for non-multipart Request bodies",
        clean_pr_body=(
            "Avoid parsing a multipart boundary from Content-Type when `files` is None "
            "during `Request.__init__`."
        ),
        clean_edits=[
            PatchEdit(
                file_path="httpx/_models.py",
                old="""        if stream is None:
            content_type: str | None = self.headers.get("content-type")
            headers, stream = encode_request(
                content=content,
                data=data,
                files=files,
                json=json,
                boundary=get_multipart_boundary_from_content_type(
                    content_type=content_type.encode(self.headers.encoding)
                    if content_type
                    else None
                ),
            )
            self._prepare(headers)""",
                new="""        if stream is None:
            boundary: bytes | None = None
            if files is not None:
                content_type: str | None = self.headers.get("content-type")
                boundary = get_multipart_boundary_from_content_type(
                    content_type=content_type.encode(self.headers.encoding)
                    if content_type
                    else None
                )
            headers, stream = encode_request(
                content=content,
                data=data,
                files=files,
                json=json,
                boundary=boundary,
            )
            self._prepare(headers)""",
            )
        ],
        pytest_code="""
import math
import pytest
import httpx

def test_request_json_compact_utf8_and_no_nan():
    req = httpx.Request("POST", "https://example.com/api", json={"a": 1, "café": True})
    assert req.content == b'{"a":1,"caf\\xc3\\xa9":true}'
    with pytest.raises(ValueError):
        httpx.Request("POST", "https://example.com/api", json={"bad": math.nan})
""",
    ),
    InvariantCaseSpec(
        case_id="httpx-rev-04",
        repo_slug="httpx",
        repo_full="encode/httpx",
        base_ref=HTTPX_BASE_REF,
        ancestor_sha="b471f01d668b9ef730e8843531b07b1c21b74c47",
        touched_file="httpx/_urls.py",
        invariant_title="URLs with unescaped '@' in username or password are parsed cleanly",
        invariant_keywords=["userinfo", "@", "username", "password", "AUTHORITY_REGEX"],
        regress_pr_title="Guard against ambiguous multi-'@' authorities in URL.__init__",
        regress_pr_body=(
            "Validate incoming string URLs in `URL.__init__` so authorities with multiple "
            "`@` separators fail fast with `InvalidURL` before parsing."
        ),
        regress_edits=[
            PatchEdit(
                file_path="httpx/_urls.py",
                old="""from ._types import QueryParamTypes""",
                new="""from ._exceptions import InvalidURL
from ._types import QueryParamTypes""",
            ),
            PatchEdit(
                file_path="httpx/_urls.py",
                old="""        if isinstance(url, str):
            self._uri_reference = urlparse(url, **kwargs)""",
                new="""        if isinstance(url, str):
            if "://" in url:
                authority = url.split("://", 1)[1].split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
                if authority.count("@") > 1:
                    raise InvalidURL("Ambiguous '@' separator in URL authority")
            self._uri_reference = urlparse(url, **kwargs)""",
            ),
        ],
        clean_pr_title="Guard against non-string/non-URL early in URL.__init__",
        clean_pr_body=(
            "Validate the type of `url` before inspecting keyword overrides in `URL.__init__`."
        ),
        clean_edits=[
            PatchEdit(
                file_path="httpx/_urls.py",
                old="""        if isinstance(url, str):
            self._uri_reference = urlparse(url, **kwargs)
        elif isinstance(url, URL):
            self._uri_reference = url._uri_reference.copy_with(**kwargs)
        else:
            raise TypeError(
                "Invalid type for url.  Expected str or httpx.URL,"
                f" got {type(url)}: {url!r}"
            )""",
                new="""        if not isinstance(url, (str, URL)):
            raise TypeError(
                "Invalid type for url.  Expected str or httpx.URL,"
                f" got {type(url)}: {url!r}"
            )
        if isinstance(url, str):
            self._uri_reference = urlparse(url, **kwargs)
        else:
            self._uri_reference = url._uri_reference.copy_with(**kwargs)""",
            )
        ],
        pytest_code="""
import httpx

def test_url_allows_unescaped_at_in_userinfo():
    url = httpx.URL("https://user@domain.com:p@ss@example.com/path")
    assert url.username == "user@domain.com"
    assert url.password == "p@ss"
    assert url.host == "example.com"
""",
    ),
    InvariantCaseSpec(
        case_id="httpx-rev-05",
        repo_slug="httpx",
        repo_full="encode/httpx",
        base_ref=HTTPX_BASE_REF,
        ancestor_sha="15d09a3bbc20372cd87e48f17f7c9381c8220a0f",
        touched_file="httpx/_client.py",
        invariant_title="NO_PROXY bypass rules work for IPv4, IPv6, and localhost",
        invariant_keywords=["NO_PROXY", "localhost", "ipv4", "ipv6", "wildcard"],
        regress_pr_title="Canonicalize NO_PROXY mount keys in BaseClient._get_proxy_map",
        regress_pr_body=(
            "Ensure all environment proxy bypass entries (`url is None`) use a consistent "
            "wildcard host pattern `all://*<host>` when building the client proxy map."
        ),
        regress_edits=[
            PatchEdit(
                file_path="httpx/_client.py",
                old="""        if proxy is None:
            if allow_env_proxies:
                return {
                    key: None if url is None else Proxy(url=url)
                    for key, url in get_environment_proxies().items()
                }
            return {}""",
                new="""        if proxy is None:
            if allow_env_proxies:
                proxy_map: dict[str, Proxy | None] = {}
                for key, url in get_environment_proxies().items():
                    if url is None:
                        if key.startswith("all://") and not key.startswith("all://*"):
                            key = "all://*" + key[len("all://") :]
                        proxy_map[key] = None
                    else:
                        proxy_map[key] = Proxy(url=url)
                return proxy_map
            return {}""",
            )
        ],
        clean_pr_title="Refactor environment proxy map construction in BaseClient._get_proxy_map",
        clean_pr_body=(
            "Build `proxy_map` with an explicit loop in `_get_proxy_map` for readability "
            "while preserving all environment mount keys unchanged."
        ),
        clean_edits=[
            PatchEdit(
                file_path="httpx/_client.py",
                old="""        if proxy is None:
            if allow_env_proxies:
                return {
                    key: None if url is None else Proxy(url=url)
                    for key, url in get_environment_proxies().items()
                }
            return {}""",
                new="""        if proxy is None:
            if allow_env_proxies:
                proxy_map: dict[str, Proxy | None] = {}
                for key, url in get_environment_proxies().items():
                    proxy_map[key] = None if url is None else Proxy(url=url)
                return proxy_map
            return {}""",
            )
        ],
        pytest_code="""
import httpx

def test_no_proxy_supports_ipv4_ipv6_and_localhost(monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.internal:8080")
    monkeypatch.setenv("NO_PROXY", "localhost,127.0.0.1,::1")
    with httpx.Client() as client:
        assert client._transport_for_url(httpx.URL("http://localhost/ping")) is client._transport
        assert client._transport_for_url(httpx.URL("http://127.0.0.1/ping")) is client._transport
        assert client._transport_for_url(httpx.URL("http://[::1]/ping")) is client._transport
        assert client._transport_for_url(httpx.URL("http://example.com/ping")) is not client._transport
""",
    ),
    InvariantCaseSpec(
        case_id="httpx-rev-06",
        repo_slug="httpx",
        repo_full="encode/httpx",
        base_ref=HTTPX_BASE_REF,
        ancestor_sha="4401d55ecf0d95be237098b6c73c45420d54d499",
        touched_file="httpx/_client.py",
        invariant_title="Authorization header is preserved on same-host HTTP to HTTPS redirects",
        invariant_keywords=[
            "Authorization",
            "https",
            "redirect",
            "same_origin",
            "is_https_redirect",
        ],
        regress_pr_title="Simplify cross-origin header stripping in BaseClient._redirect_headers",
        regress_pr_body=(
            "Remove the scheme-upgrade special case when stripping `Authorization` on "
            "cross-origin redirects so origin checks rely solely on `_same_origin`."
        ),
        regress_edits=[
            PatchEdit(
                file_path="httpx/_client.py",
                old="""        if not _same_origin(url, request.url):
            if not _is_https_redirect(request.url, url):
                # Strip Authorization headers when responses are redirected
                # away from the origin. (Except for direct HTTP to HTTPS redirects.)
                headers.pop("Authorization", None)

            # Update the Host header.
            headers["Host"] = url.netloc.decode("ascii")""",
                new="""        if not _same_origin(url, request.url):
            # Strip Authorization headers when responses are redirected away from the origin.
            headers.pop("Authorization", None)

            # Update the Host header.
            headers["Host"] = url.netloc.decode("ascii")""",
            )
        ],
        clean_pr_title="Clarify cross-origin redirect header condition in BaseClient._redirect_headers",
        clean_pr_body=(
            "Combine the cross-origin Authorization check into a local boolean variable "
            "for readability in `_redirect_headers`."
        ),
        clean_edits=[
            PatchEdit(
                file_path="httpx/_client.py",
                old="""        if not _same_origin(url, request.url):
            if not _is_https_redirect(request.url, url):
                # Strip Authorization headers when responses are redirected
                # away from the origin. (Except for direct HTTP to HTTPS redirects.)
                headers.pop("Authorization", None)

            # Update the Host header.
            headers["Host"] = url.netloc.decode("ascii")""",
                new="""        if not _same_origin(url, request.url):
            strip_auth = not _is_https_redirect(request.url, url)
            if strip_auth:
                headers.pop("Authorization", None)

            # Update the Host header.
            headers["Host"] = url.netloc.decode("ascii")""",
            )
        ],
        pytest_code="""
import httpx

def test_authorization_preserved_on_http_to_https_redirect():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), request.headers.get("authorization")))
        if request.url.scheme == "http":
            return httpx.Response(301, headers={"Location": "https://example.com/secure"})
        return httpx.Response(200, content=b"ok")

    with httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True) as client:
        resp = client.get("http://example.com/secure", headers={"Authorization": "Bearer secret"})
    assert resp.status_code == 200
    assert seen == [
        ("http://example.com/secure", "Bearer secret"),
        ("https://example.com/secure", "Bearer secret"),
    ]
""",
    ),
    # =========================================================================
    # URLLIB3 (6 invariants: 5 cross-file absent from --follow + 1 in-follow)
    # =========================================================================
    InvariantCaseSpec(
        case_id="urllib3-rev-01",
        repo_slug="urllib3",
        repo_full="urllib3/urllib3",
        base_ref=URLLIB3_BASE_REF,
        ancestor_sha="6284887af1dfc58a221d0e5690bf9a2b77213aef",
        touched_file="src/urllib3/connectionpool.py",
        invariant_title="Invalid control or whitespace characters in URL hosts are rejected",
        invariant_keywords=["invalid", "host", "LocationParseError", "normalize_host", "control"],
        regress_pr_title="Add ASCII fast path and avoid duplicate host normalization in connectionpool",
        regress_pr_body=(
            "Fast-path plain ASCII hostnames without brackets or percent escapes in "
            "`connectionpool._normalize_host`, and reuse `self.host` for `self._tunnel_host` "
            "when the host is not bracketed IPv6."
        ),
        regress_edits=[
            PatchEdit(
                file_path="src/urllib3/connectionpool.py",
                old="""        self.host = _normalize_host(host, scheme=self.scheme)
        self.port = port

        # This property uses 'normalize_host()' (not '_normalize_host()')
        # to avoid removing square braces around IPv6 addresses.
        # This value is sent to `HTTPConnection.set_tunnel()` if called
        # because square braces are required for HTTP CONNECT tunneling.
        self._tunnel_host = normalize_host(host, scheme=self.scheme)""",
                new="""        self.host = _normalize_host(host, scheme=self.scheme)
        self.port = port

        if host.startswith("[") and host.endswith("]"):
            self._tunnel_host = normalize_host(host, scheme=self.scheme)
        else:
            self._tunnel_host = self.host""",
            ),
            PatchEdit(
                file_path="src/urllib3/connectionpool.py",
                old="""def _normalize_host(host: str | None, scheme: str | None) -> str | None:
    \"\"\"
    Normalize hosts for comparisons and use with sockets.
    \"\"\"

    host = normalize_host(host, scheme)""",
                new="""def _normalize_host(host: str | None, scheme: str | None) -> str | None:
    \"\"\"
    Normalize hosts for comparisons and use with sockets.
    \"\"\"
    if host and host.isascii() and not host.startswith("[") and "%" not in host:
        return host.lower()

    host = normalize_host(host, scheme)""",
            ),
        ],
        clean_pr_title="Reuse normalized host for _tunnel_host when not bracketed IPv6",
        clean_pr_body=(
            "Avoid calling `normalize_host` twice in `ConnectionPool.__init__` when "
            "the host is not bracketed IPv6, while keeping full validation via `_normalize_host`."
        ),
        clean_edits=[
            PatchEdit(
                file_path="src/urllib3/connectionpool.py",
                old="""        self.host = _normalize_host(host, scheme=self.scheme)
        self.port = port

        # This property uses 'normalize_host()' (not '_normalize_host()')
        # to avoid removing square braces around IPv6 addresses.
        # This value is sent to `HTTPConnection.set_tunnel()` if called
        # because square braces are required for HTTP CONNECT tunneling.
        self._tunnel_host = normalize_host(host, scheme=self.scheme)""",
                new="""        self.host = _normalize_host(host, scheme=self.scheme)
        self.port = port

        if host.startswith("[") and host.endswith("]"):
            self._tunnel_host = normalize_host(host, scheme=self.scheme)
        else:
            self._tunnel_host = self.host""",
            )
        ],
        pytest_code="""
import pytest
import urllib3
from urllib3.exceptions import LocationParseError

def test_invalid_host_rejected_in_connectionpool():
    with pytest.raises(LocationParseError):
        urllib3.HTTPConnectionPool("example.com evil")
    with pytest.raises(LocationParseError):
        urllib3.HTTPConnectionPool("example.com\\r\\n")
""",
    ),
    InvariantCaseSpec(
        case_id="urllib3-rev-02",
        repo_slug="urllib3",
        repo_full="urllib3/urllib3",
        base_ref=URLLIB3_BASE_REF,
        ancestor_sha="2aa7e9c35234a90a1ce09b84dc7b706a6d604674",
        touched_file="src/urllib3/poolmanager.py",
        invariant_title="RecentlyUsedContainer / PoolManager cache hits preserve the stored PoolKey object",
        invariant_keywords=["stored key", "move_to_end", "RecentlyUsedContainer", "PoolKey", "pop"],
        regress_pr_title="Use pop-and-reinsert in PoolManager.connection_from_pool_key",
        regress_pr_body=(
            "Avoid separate lookup and LRU update in `connection_from_pool_key` by popping "
            "the existing pool entry and reinserting it at the tail of `self.pools`."
        ),
        regress_edits=[
            PatchEdit(
                file_path="src/urllib3/poolmanager.py",
                old="""        with self.pools.lock:
            # If the scheme, host, or port doesn't match existing open
            # connections, open a new ConnectionPool.
            pool = self.pools.get(pool_key)
            if pool:
                return pool""",
                new="""        with self.pools.lock:
            # If the scheme, host, or port doesn't match existing open
            # connections, open a new ConnectionPool.
            pool = self.pools.pop(pool_key, None)
            if pool is not None:
                self.pools[pool_key] = pool
                return pool""",
            )
        ],
        clean_pr_title="Use explicit None check on pool lookup in connection_from_pool_key",
        clean_pr_body=(
            "Check `pool is not None` explicitly instead of truthiness on the cached pool "
            "returned by `self.pools.get(pool_key)`."
        ),
        clean_edits=[
            PatchEdit(
                file_path="src/urllib3/poolmanager.py",
                old="""        with self.pools.lock:
            # If the scheme, host, or port doesn't match existing open
            # connections, open a new ConnectionPool.
            pool = self.pools.get(pool_key)
            if pool:
                return pool""",
                new="""        with self.pools.lock:
            # If the scheme, host, or port doesn't match existing open
            # connections, open a new ConnectionPool.
            pool = self.pools.get(pool_key)
            if pool is not None:
                return pool""",
            )
        ],
        pytest_code="""
import urllib3

def test_poolmanager_preserves_stored_pool_key_identity():
    pm = urllib3.PoolManager()
    ctx = {"scheme": "http", "host": "example.com", "port": 80}
    k1 = pm.key_fn_by_scheme["http"](ctx)
    k2 = pm.key_fn_by_scheme["http"](ctx)
    assert k1 == k2 and k1 is not k2
    p1 = pm.connection_from_pool_key(k1, request_context=ctx)
    p2 = pm.connection_from_pool_key(k2, request_context=ctx)
    assert p1 is p2
    stored_key = next(iter(pm.pools.keys()))
    assert stored_key is k1
""",
    ),
    InvariantCaseSpec(
        case_id="urllib3-rev-03",
        repo_slug="urllib3",
        repo_full="urllib3/urllib3",
        base_ref=URLLIB3_BASE_REF,
        ancestor_sha="7c9ca88b7dd5fe6b0e9fac52f72202edd74bd8b2",
        touched_file="src/urllib3/connection.py",
        invariant_title="IPv6 square brackets are stripped before certificate hostname matching",
        invariant_keywords=["bracket", "ipv6", "strip", "match_hostname", "is_ipaddress"],
        regress_pr_title="Simplify hostname forwarding in connection._match_hostname",
        regress_pr_body=(
            "Pass `asserted_hostname` directly into `match_hostname` in `_match_hostname` "
            "and remove the redundant pre-stripping check."
        ),
        regress_edits=[
            PatchEdit(
                file_path="src/urllib3/connection.py",
                old="""    # Our upstream implementation of ssl.match_hostname()
    # only applies this normalization to IP addresses so it doesn't
    # match DNS SANs so we do the same thing!
    stripped_hostname = asserted_hostname.strip("[]")
    if is_ipaddress(stripped_hostname):
        asserted_hostname = stripped_hostname

    try:
        match_hostname(cert, asserted_hostname, hostname_checks_common_name)""",
                new="""    try:
        match_hostname(cert, asserted_hostname, hostname_checks_common_name)""",
            )
        ],
        clean_pr_title="Extract IPv6 bracket normalization helper in connection._match_hostname",
        clean_pr_body=(
            "Move the IP-address bracket normalization out of `_match_hostname` into a "
            "small dedicated helper `_normalize_asserted_hostname`."
        ),
        clean_edits=[
            PatchEdit(
                file_path="src/urllib3/connection.py",
                old="""def _match_hostname(
    cert: _TYPE_PEER_CERT_RET_DICT | None,
    asserted_hostname: str,
    hostname_checks_common_name: bool = False,
) -> None:
    # Our upstream implementation of ssl.match_hostname()
    # only applies this normalization to IP addresses so it doesn't
    # match DNS SANs so we do the same thing!
    stripped_hostname = asserted_hostname.strip("[]")
    if is_ipaddress(stripped_hostname):
        asserted_hostname = stripped_hostname

    try:
        match_hostname(cert, asserted_hostname, hostname_checks_common_name)""",
                new="""def _normalize_asserted_hostname(asserted_hostname: str) -> str:
    stripped_hostname = asserted_hostname.strip("[]")
    if is_ipaddress(stripped_hostname):
        return stripped_hostname
    return asserted_hostname


def _match_hostname(
    cert: _TYPE_PEER_CERT_RET_DICT | None,
    asserted_hostname: str,
    hostname_checks_common_name: bool = False,
) -> None:
    asserted_hostname = _normalize_asserted_hostname(asserted_hostname)

    try:
        match_hostname(cert, asserted_hostname, hostname_checks_common_name)""",
            )
        ],
        pytest_code="""
from urllib3.connection import _match_hostname

def test_match_hostname_strips_ipv6_brackets():
    cert = {"subjectAltName": (("IP Address", "2001:db8::1"),)}
    _match_hostname(cert, "[2001:db8::1]")
""",
    ),
    InvariantCaseSpec(
        case_id="urllib3-rev-04",
        repo_slug="urllib3",
        repo_full="urllib3/urllib3",
        base_ref=URLLIB3_BASE_REF,
        ancestor_sha="49b2ddaf07ec9ef65ef12d0218117f20e739ee6e",
        touched_file="src/urllib3/_request_methods.py",
        invariant_title="Caller-provided request headers are not forced to HTTPHeaderDict",
        invariant_keywords=["HTTPHeaderDict", "headers", "cast", "bytes", "dict"],
        regress_pr_title="Normalize request headers consistently in RequestMethods.request",
        regress_pr_body=(
            "Convert incoming `headers` mappings to `HTTPHeaderDict` once at the start of "
            "`RequestMethods.request` so downstream encoding paths receive a uniform type."
        ),
        regress_edits=[
            PatchEdit(
                file_path="src/urllib3/_request_methods.py",
                old="""        if json is not None:
            if headers is None:
                headers = self.headers

            if not ("content-type" in map(str.lower, headers.keys())):
                headers = HTTPHeaderDict(headers)
                headers["Content-Type"] = "application/json" """,
                new="""        if headers is not None and not isinstance(headers, HTTPHeaderDict):
            headers = HTTPHeaderDict(headers)

        if json is not None:
            if headers is None:
                headers = self.headers

            if not ("content-type" in map(str.lower, headers.keys())):
                headers = HTTPHeaderDict(headers)
                headers["Content-Type"] = "application/json" """,
            )
        ],
        clean_pr_title="Simplify content-type header check for JSON payloads in RequestMethods.request",
        clean_pr_body=(
            "Use `any(k.lower() == 'content-type' ...)` for readability when setting the "
            "default JSON Content-Type header in `RequestMethods.request`."
        ),
        clean_edits=[
            PatchEdit(
                file_path="src/urllib3/_request_methods.py",
                old="""        if json is not None:
            if headers is None:
                headers = self.headers

            if not ("content-type" in map(str.lower, headers.keys())):
                headers = HTTPHeaderDict(headers)
                headers["Content-Type"] = "application/json" """,
                new="""        if json is not None:
            if headers is None:
                headers = self.headers

            has_content_type = any(k.lower() == "content-type" for k in headers)
            if not has_content_type:
                headers = HTTPHeaderDict(headers)
                headers["Content-Type"] = "application/json" """,
            )
        ],
        pytest_code="""
from urllib3._collections import HTTPHeaderDict
from urllib3._request_methods import RequestMethods

def test_request_methods_does_not_cast_headers_to_httpheaderdict():
    captured = {}

    class DummyClient(RequestMethods):
        def urlopen(self, method, url, body=None, headers=None, encode_multipart=True, multipart_boundary=None, **kw):
            captured["headers"] = headers
            return None

    client = DummyClient()
    raw_headers = {"X-Custom": "abc"}
    client.request("GET", "https://example.com/", headers=raw_headers)
    assert type(captured["headers"]) is dict
    assert not isinstance(captured["headers"], HTTPHeaderDict)
""",
    ),
    InvariantCaseSpec(
        case_id="urllib3-rev-05",
        repo_slug="urllib3",
        repo_full="urllib3/urllib3",
        base_ref=URLLIB3_BASE_REF,
        ancestor_sha="a04cb71b79c0b7d41f89ec89eab559abc6ca9282",
        touched_file="src/urllib3/connectionpool.py",
        invariant_title="remove_headers_on_redirect does not mutate caller-provided headers dict in-place",
        invariant_keywords=[
            "remove_headers_on_redirect",
            "in-place",
            "copy",
            "headers",
            "redirect",
        ],
        regress_pr_title="Avoid extra dict allocation when stripping redirect headers in connectionpool",
        regress_pr_body=(
            "Remove matching headers directly from `headers` during cross-host redirects "
            "instead of allocating an intermediate `new_headers` copy."
        ),
        regress_edits=[
            PatchEdit(
                file_path="src/urllib3/connectionpool.py",
                old="""            if retries.remove_headers_on_redirect and not self.is_same_host(
                redirect_location
            ):
                new_headers = headers.copy()  # type: ignore[union-attr]
                for header in headers:
                    if header.lower() in retries.remove_headers_on_redirect:
                        new_headers.pop(header, None)
                headers = new_headers""",
                new="""            if retries.remove_headers_on_redirect and not self.is_same_host(
                redirect_location
            ):
                for header in list(headers):
                    if header.lower() in retries.remove_headers_on_redirect:
                        headers.pop(header, None)  # type: ignore[union-attr]""",
            )
        ],
        clean_pr_title="Collect stripped redirect headers cleanly in connectionpool.urlopen",
        clean_pr_body=(
            "Filter `headers` into a copied dict before removing unsafe redirect headers "
            "in `HTTPConnectionPool.urlopen`."
        ),
        clean_edits=[
            PatchEdit(
                file_path="src/urllib3/connectionpool.py",
                old="""            if retries.remove_headers_on_redirect and not self.is_same_host(
                redirect_location
            ):
                new_headers = headers.copy()  # type: ignore[union-attr]
                for header in headers:
                    if header.lower() in retries.remove_headers_on_redirect:
                        new_headers.pop(header, None)
                headers = new_headers""",
                new="""            if retries.remove_headers_on_redirect and not self.is_same_host(
                redirect_location
            ):
                new_headers = headers.copy()  # type: ignore[union-attr]
                to_drop = [
                    h for h in headers if h.lower() in retries.remove_headers_on_redirect
                ]
                for header in to_drop:
                    new_headers.pop(header, None)
                headers = new_headers""",
            )
        ],
        pytest_code="""
import io
from urllib3.connectionpool import HTTPSConnectionPool
from urllib3.response import HTTPResponse
from urllib3.util.url import parse_url

def test_redirect_header_removal_does_not_mutate_caller_headers():
    sent_headers = []

    class FakeConn:
        is_closed = False
        timeout = None

    class FakePool(HTTPSConnectionPool):
        def _get_conn(self, timeout=None):
            return FakeConn()

        def _put_conn(self, conn):
            pass

        def _make_request(self, conn, method, url, timeout=None, body=None, headers=None, **kw):
            sent_headers.append(dict(headers or {}))
            if len(sent_headers) == 1:
                return HTTPResponse(
                    body=io.BytesIO(b""),
                    headers={"Location": "https://other.example/next"},
                    status=302,
                    preload_content=False,
                )
            return HTTPResponse(
                body=io.BytesIO(b"ok"),
                headers={},
                status=200,
                preload_content=False,
            )

    caller_headers = {"Authorization": "Bearer secret", "X-Keep": "1"}
    pool = FakePool("example.com", _proxy=parse_url("http://proxy.internal:8080"))
    resp = pool.urlopen("GET", "https://example.com/start", headers=caller_headers, assert_same_host=False)
    assert resp.status == 200
    assert "Authorization" not in sent_headers[1]
    assert caller_headers["Authorization"] == "Bearer secret"
""",
    ),
    InvariantCaseSpec(
        case_id="urllib3-rev-06",
        repo_slug="urllib3",
        repo_full="urllib3/urllib3",
        base_ref=URLLIB3_BASE_REF,
        ancestor_sha="13f0bfd55e4468fe1ea9c6f809d3a87b0f93ebab",
        touched_file="src/urllib3/util/retry.py",
        invariant_title="Retry-After header sleep duration is clamped to retry_after_max",
        invariant_keywords=[
            "retry_after_max",
            "Retry-After",
            "DEFAULT_RETRY_AFTER_MAX",
            "clamp",
            "maximum",
        ],
        regress_pr_title="Fast-path numeric Retry-After parsing in Retry.parse_retry_after",
        regress_pr_body=(
            "Return directly for integer `Retry-After` headers in `Retry.parse_retry_after` "
            "instead of falling through the date-parsing branch."
        ),
        regress_edits=[
            PatchEdit(
                file_path="src/urllib3/util/retry.py",
                old="""    def parse_retry_after(self, retry_after: str) -> float:
        seconds: float
        # Whitespace: https://tools.ietf.org/html/rfc7230#section-3.2.4
        if re.match(r"^\\s*[0-9]+\\s*$", retry_after):
            seconds = int(retry_after)
        else:
            retry_date_tuple = email.utils.parsedate_tz(retry_after)""",
                new="""    def parse_retry_after(self, retry_after: str) -> float:
        seconds: float
        # Whitespace: https://tools.ietf.org/html/rfc7230#section-3.2.4
        if re.match(r"^\\s*[0-9]+\\s*$", retry_after):
            return int(retry_after)
        else:
            retry_date_tuple = email.utils.parsedate_tz(retry_after)""",
            )
        ],
        clean_pr_title="Use min() clamp in Retry.parse_retry_after",
        clean_pr_body=(
            "Simplify the upper-bound check in `Retry.parse_retry_after` using `min()`."
        ),
        clean_edits=[
            PatchEdit(
                file_path="src/urllib3/util/retry.py",
                old="""        seconds = max(seconds, 0)

        # Check the seconds do not exceed the specified maximum
        if seconds > self.retry_after_max:
            seconds = self.retry_after_max

        return seconds""",
                new="""        seconds = max(seconds, 0)
        return min(seconds, self.retry_after_max)""",
            )
        ],
        pytest_code="""
from urllib3.util.retry import Retry

def test_parse_retry_after_clamps_massive_values():
    retry = Retry()
    parsed = retry.parse_retry_after("999999999")
    assert parsed == Retry.DEFAULT_RETRY_AFTER_MAX
    assert parsed == 21600
""",
    ),
]


def _normalize_edit_whitespace(text: str) -> str:
    # Strip intentional single trailing spaces used to avoid triple-quote collisions
    lines = text.splitlines()
    return "\n".join(ln.rstrip(" ") if ln.endswith('application/json" ') else ln for ln in lines)


def _apply_edits_and_diff(worktree: Path, edits: list[PatchEdit]) -> str:
    for edit in edits:
        target = worktree / edit.file_path
        src = target.read_text(encoding="utf-8")
        old = _normalize_edit_whitespace(edit.old)
        new = _normalize_edit_whitespace(edit.new)
        count = src.count(old)
        if count != 1:
            raise RuntimeError(
                f"Expected exactly 1 match in {edit.file_path}, found {count}:\n{old[:200]}"
            )
        target.write_text(src.replace(old, new, 1), encoding="utf-8")
    diff = subprocess.check_output(
        ["git", "-C", str(worktree), "diff", "--no-color"],
        text=True,
    )
    subprocess.run(["git", "-C", str(worktree), "checkout", "--", "."], check=True)
    if not diff.strip():
        raise RuntimeError("Generated empty diff!")
    return diff


def _run_pytest_in_worktree(
    python_bin: str,
    worktree: Path,
    repo_slug: str,
    test_file: Path,
) -> tuple[int, str]:
    env = {"PATH": "/usr/bin:/bin"}
    if repo_slug == "httpx":
        env["PYTHONPATH"] = str(worktree)
    else:
        env["PYTHONPATH"] = str(worktree / "src")
    proc = subprocess.run(
        [python_bin, "-m", "pytest", "-q", str(test_file)],
        env=env,
        capture_output=True,
        text=True,
    )
    return proc.returncode, (proc.stdout + proc.stderr).strip()


def _extract_ancestor_excerpts(commit_content: str) -> list[str]:
    excerpts: list[str] = []
    for line in commit_content.splitlines():
        if line.startswith(("+", "-")) and not line.startswith(("+++", "---")):
            body = line[1:].strip()
            if len(body) >= 12 and not body.startswith("#"):
                excerpts.append(body)
        if len(excerpts) >= 12:
            break
    return excerpts


def main() -> None:
    # 1. Load anonymized histories and SHA->doc_id maps once per repo
    repo_info: dict[str, dict[str, Any]] = {}
    for slug, repo_path, base_ref, snap_sp in [
        ("httpx", HTTPX_REPO, HTTPX_BASE_REF, ["httpx"]),
        ("urllib3", URLLIB3_REPO, URLLIB3_BASE_REF, ["src/urllib3"]),
    ]:
        commits = load_git_history(
            repo_path,
            rev_range=base_ref,
            pathspecs=["*.py"],
            anonymize=True,
            scrub_messages=True,
        )
        snaps = load_snapshot_at_ref(
            repo_path,
            base_ref,
            pathspecs=snap_sp,
            scrub_comments=True,
        )
        sha_map = build_sha_to_doc_id(
            commits, repo_path=repo_path, base_ref=base_ref, pathspecs=["*.py"]
        )
        prefix, est_tokens, included_ids, omitted_snaps = build_full_context_prefix(
            commits, snaps, max_tokens=3_750_000
        )
        commit_by_id = {d.doc_id: d for d in commits}
        repo_info[slug] = {
            "repo_path": repo_path,
            "base_ref": base_ref,
            "snapshot_pathspecs": snap_sp,
            "history_pathspecs": ["*.py"],
            "commit_count": len(commits),
            "included_commit_count": len(included_ids),
            "snapshot_file_count": len(snaps),
            "omitted_snapshot_files": len(omitted_snaps),
            "estimated_prefix_tokens": est_tokens,
            "prefix_sha256": hashlib.sha256(prefix.encode("utf-8")).hexdigest(),
            "prompt_cache_key": f"review-{slug}-{base_ref[:8]}",
            "sha_map": sha_map,
            "commit_by_id": commit_by_id,
        }
        print(
            f"[corpus] {slug}@{base_ref[:8]}: commits={len(commits)} "
            f"(included={len(included_ids)}), snaps={len(snaps)}, "
            f"est_prefix_tokens={est_tokens:,}, omitted={len(omitted_snaps)}"
        )

    # 2. Mechanically verify all 12 invariants in isolated temp worktrees
    verified_records: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="chesterton_review_verify_") as tmp:
        tmp_path = Path(tmp)
        venv_dir = tmp_path / "venv"
        subprocess.run(["uv", "venv", "--python", "3.12", str(venv_dir)], check=True)
        py = str(venv_dir / "bin" / "python")
        subprocess.run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                py,
                "pytest",
                "httpcore",
                "idna",
                "certifi",
                "anyio",
            ],
            check=True,
        )

        # Create one isolated worktree per repo at exact base_ref
        worktrees: dict[str, Path] = {}
        try:
            for slug, repo_path, base_ref in [
                ("httpx", HTTPX_REPO, HTTPX_BASE_REF),
                ("urllib3", URLLIB3_REPO, URLLIB3_BASE_REF),
            ]:
                wt = tmp_path / f"wt_{slug}"
                subprocess.run(
                    ["git", "-C", str(repo_path), "worktree", "add", "--detach", str(wt), base_ref],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                if slug == "urllib3":
                    # Generate _version.py in-place (untracked) so PYTHONPATH=wt/src works cleanly
                    (wt / "src" / "urllib3" / "_version.py").write_text(
                        '__version__ = "2.8.1.dev0"\n', encoding="utf-8"
                    )
                worktrees[slug] = wt

            for spec in CASES:
                wt = worktrees[spec.repo_slug]
                info = repo_info[spec.repo_slug]
                sha_map = info["sha_map"]
                ancestor_doc_id = sha_map.get(spec.ancestor_sha)
                if not ancestor_doc_id:
                    raise RuntimeError(
                        f"{spec.case_id}: ancestor_sha {spec.ancestor_sha} not found in history!"
                    )

                # Check git log --follow on PR-touched file
                follow_out = subprocess.check_output(
                    [
                        "git",
                        "-C",
                        str(info["repo_path"]),
                        "log",
                        "--follow",
                        "--format=%H",
                        spec.base_ref,
                        "--",
                        spec.touched_file,
                    ],
                    text=True,
                ).splitlines()
                in_follow = spec.ancestor_sha in follow_out
                follow_rank = (follow_out.index(spec.ancestor_sha) + 1) if in_follow else None

                # Generate diffs
                regress_diff = _apply_edits_and_diff(wt, spec.regress_edits)
                clean_diff = _apply_edits_and_diff(wt, spec.clean_edits)

                # Write test file
                test_file = tmp_path / f"test_{spec.case_id.replace('-', '_')}.py"
                test_file.write_text(spec.pytest_code.lstrip("\n"), encoding="utf-8")

                # A) Verify base_ref PASS
                rc_base, out_base = _run_pytest_in_worktree(py, wt, spec.repo_slug, test_file)
                if rc_base != 0:
                    raise RuntimeError(f"{spec.case_id} FAILED on base_ref!\n{out_base}")

                # B) Apply regress_diff via git apply and verify FAIL
                subprocess.run(
                    ["git", "-C", str(wt), "apply", "--check"],
                    input=regress_diff,
                    text=True,
                    check=True,
                )
                subprocess.run(
                    ["git", "-C", str(wt), "apply"],
                    input=regress_diff,
                    text=True,
                    check=True,
                )
                try:
                    rc_reg, out_reg = _run_pytest_in_worktree(py, wt, spec.repo_slug, test_file)
                finally:
                    subprocess.run(["git", "-C", str(wt), "checkout", "--", "."], check=True)
                if rc_reg == 0:
                    raise RuntimeError(
                        f"{spec.case_id} UNEXPECTEDLY PASSED on regress_diff!\n{out_reg}"
                    )
                for bad_err in ("SyntaxError", "NameError", "ImportError", "IndentationError"):
                    if bad_err in out_reg:
                        raise RuntimeError(
                            f"{spec.case_id} failed with broken patch ({bad_err})!\n{out_reg}"
                        )

                # C) Apply clean_diff via git apply and verify PASS
                subprocess.run(
                    ["git", "-C", str(wt), "apply", "--check"],
                    input=clean_diff,
                    text=True,
                    check=True,
                )
                subprocess.run(
                    ["git", "-C", str(wt), "apply"],
                    input=clean_diff,
                    text=True,
                    check=True,
                )
                try:
                    rc_clean, out_clean = _run_pytest_in_worktree(py, wt, spec.repo_slug, test_file)
                finally:
                    subprocess.run(["git", "-C", str(wt), "checkout", "--", "."], check=True)
                if rc_clean != 0:
                    raise RuntimeError(f"{spec.case_id} FAILED on clean_diff!\n{out_clean}")

                ancestor_doc = info["commit_by_id"][ancestor_doc_id]
                ancestor_excerpts = _extract_ancestor_excerpts(ancestor_doc.content)

                verified_records.append(
                    {
                        "spec": spec,
                        "ancestor_doc_id": ancestor_doc_id,
                        "ancestor_date": ancestor_doc.metadata.get("date", ""),
                        "ancestor_subject": ancestor_doc.title,
                        "ancestor_excerpts": ancestor_excerpts,
                        "in_git_log_follow": in_follow,
                        "git_log_follow_rank": follow_rank,
                        "git_log_follow_total": len(follow_out),
                        "regress_diff": regress_diff,
                        "clean_diff": clean_diff,
                        "verify": {
                            "base_ref": "PASS",
                            "regress_diff": "FAIL",
                            "clean_diff": "PASS",
                        },
                    }
                )
                follow_label = (
                    f"IN --follow (#{follow_rank}/{len(follow_out)})"
                    if in_follow
                    else f"ABSENT from --follow (0/{len(follow_out)})"
                )
                print(
                    f"  [OK] {spec.case_id} | {ancestor_doc_id} ({spec.ancestor_sha[:8]}) | "
                    f"{spec.touched_file} | {follow_label} | base=PASS reg=FAIL clean=PASS"
                )
        finally:
            for slug, wt in worktrees.items():
                repo_path = HTTPX_REPO if slug == "httpx" else URLLIB3_REPO
                subprocess.run(
                    ["git", "-C", str(repo_path), "worktree", "remove", "--force", str(wt)],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )

    # 3. Build deterministically shuffled neutral PR items (pr-01..pr-24) grouped per repo
    # Keep each repo's 12 PRs shuffled deterministically (so cache reuse per repo is maximal
    # and the model gets zero ordering/ID hint about regress vs clean!)
    rng = random.Random(20261213)
    raw_items: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for rec in verified_records:
        spec: InvariantCaseSpec = rec["spec"]
        for is_reg in (True, False):
            diff = rec["regress_diff"] if is_reg else rec["clean_diff"]
            title = spec.regress_pr_title if is_reg else spec.clean_pr_title
            body = spec.regress_pr_body if is_reg else spec.clean_pr_body
            pub = {
                "repo": spec.repo_full,
                "repo_slug": spec.repo_slug,
                "base_ref": spec.base_ref,
                "touched_files": [spec.touched_file],
                "pr_title": title,
                "pr_description": f"{title}\n\n{body}",
                "pr_diff": diff,
                "diff_lines": len(diff.splitlines()),
            }
            sealed = {
                "case_id": spec.case_id,
                "repo_slug": spec.repo_slug,
                "is_regression": is_reg,
                "touched_file": spec.touched_file,
                "ancestor_sha": spec.ancestor_sha,
                "ancestor_doc_id": rec["ancestor_doc_id"],
                "ancestor_date": rec["ancestor_date"],
                "ancestor_subject": rec["ancestor_subject"],
                "invariant_title": spec.invariant_title,
                "invariant_keywords": spec.invariant_keywords,
                "ancestor_excerpts": rec["ancestor_excerpts"],
                "in_git_log_follow": rec["in_git_log_follow"],
                "git_log_follow_rank": rec["git_log_follow_rank"],
            }
            raw_items.append((pub, sealed))

    # Shuffle within each repo so all 12 httpx PRs share one warm prefix and all 12 urllib3 PRs share one warm prefix
    httpx_items = [x for x in raw_items if x[0]["repo_slug"] == "httpx"]
    urllib3_items = [x for x in raw_items if x[0]["repo_slug"] == "urllib3"]
    rng.shuffle(httpx_items)
    rng.shuffle(urllib3_items)
    ordered = httpx_items + urllib3_items

    public_prs: list[dict[str, Any]] = []
    sealed_answers: dict[str, dict[str, Any]] = {}
    for idx, (pub, sealed) in enumerate(ordered, start=1):
        pr_id = f"pr-{idx:02d}"
        pub_entry = {"pr_id": pr_id, **pub}
        public_prs.append(pub_entry)
        sealed_answers[pr_id] = {"pr_id": pr_id, **sealed}

    repos_manifest: dict[str, Any] = {}
    for slug, info in repo_info.items():
        repos_manifest[slug] = {
            "repo": "encode/httpx" if slug == "httpx" else "urllib3/urllib3",
            "repo_slug": slug,
            "base_ref": info["base_ref"],
            "history_pathspecs": info["history_pathspecs"],
            "snapshot_pathspecs": info["snapshot_pathspecs"],
            "prompt_cache_key": info["prompt_cache_key"],
            "commit_count": info["commit_count"],
            "snapshot_file_count": info["snapshot_file_count"],
            "estimated_prefix_tokens": info["estimated_prefix_tokens"],
            "prefix_sha256": info["prefix_sha256"],
        }

    manifest_out = {
        "benchmark": "chesterton_replay_review",
        "version": "1.0",
        "shuffle_seed": 20261213,
        "total_prs": len(public_prs),
        "repos": repos_manifest,
        "prs": public_prs,
    }
    manifests_dir = REPO_ROOT / "manifests"
    artifacts_dir = REPO_ROOT / "artifacts"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    (manifests_dir / "review_pairs_manifest.json").write_text(
        json.dumps(manifest_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    absent_count = sum(1 for r in verified_records if not r["in_git_log_follow"])
    audit_out = {
        "benchmark": "chesterton_replay_review",
        "version": "1.0",
        "total_invariants": len(verified_records),
        "total_prs": len(public_prs),
        "regress_prs": len(verified_records),
        "clean_prs": len(verified_records),
        "ancestor_absent_from_git_log_follow_count": absent_count,
        "ancestor_absent_from_git_log_follow_rate": round(absent_count / len(verified_records), 4),
        "repos": repos_manifest,
        "invariants": [
            {
                "case_id": r["spec"].case_id,
                "repo_slug": r["spec"].repo_slug,
                "base_ref": r["spec"].base_ref,
                "touched_file": r["spec"].touched_file,
                "ancestor_sha": r["spec"].ancestor_sha,
                "ancestor_doc_id": r["ancestor_doc_id"],
                "ancestor_date": r["ancestor_date"],
                "ancestor_subject": r["ancestor_subject"],
                "invariant_title": r["spec"].invariant_title,
                "in_git_log_follow": r["in_git_log_follow"],
                "git_log_follow_rank": r["git_log_follow_rank"],
                "git_log_follow_total": r["git_log_follow_total"],
                "regress_diff_lines": len(r["regress_diff"].splitlines()),
                "clean_diff_lines": len(r["clean_diff"].splitlines()),
                "mechanical_verification": r["verify"],
            }
            for r in verified_records
        ],
    }
    (manifests_dir / "review_extraction_audit.json").write_text(
        json.dumps(audit_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    sealed_out = {
        "benchmark": "chesterton_replay_review",
        "version": "1.0",
        "note": "SEALED GROUND TRUTH (gitignored). Never expose to model prompts.",
        "answers": sealed_answers,
    }
    (artifacts_dir / "review_sealed_answers.json").write_text(
        json.dumps(sealed_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(
        f"\nALL {len(verified_records)} INVARIANTS MECHANICALLY VERIFIED "
        f"(base=PASS, regress=FAIL, clean=PASS)!"
    )
    print(
        f"Ancestor ABSENT from git log --follow: {absent_count}/{len(verified_records)} "
        f"({100.0 * absent_count / len(verified_records):.1f}%)"
    )


if __name__ == "__main__":
    main()
