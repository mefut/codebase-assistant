"""One executable check per entry in evals/questions_new.jsonl."""

import re
import runpy
from contextlib import asynccontextmanager
from functools import wraps
from pathlib import Path
from typing import Annotated

import fastapi
import pytest
from fastapi import (
    APIRouter,
    BackgroundTasks,
    Body,
    Cookie,
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import FastAPIError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import FileResponse, PlainTextResponse, Response
from fastapi.routing import APIRoute
from fastapi.security import OAuth2PasswordRequestForm, OAuth2PasswordRequestFormStrict
from fastapi.sse import EventSourceResponse, ServerSentEvent
from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict

FASTAPI_ROOT = Path(__file__).resolve().parents[2] / "data" / "fastapi"


@pytest.fixture(scope="module", autouse=True)
def pinned_version():
    assert fastapi.__version__ == "0.165.0"


def test_n001_head_on_get_only_router():
    router = APIRouter()

    @router.get("/asset")
    def read_asset():
        return "asset"

    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)
    assert client.get("/asset").json() == "asset"
    rejected = client.head("/asset")
    assert rejected.status_code == 405
    assert rejected.headers["allow"] == "GET"

    @router.head("/asset")
    def asset_metadata():
        return Response(headers={"X-Asset": "ready"})

    head = client.head("/asset")
    assert head.status_code == 200
    assert head.headers["x-asset"] == "ready"


def test_n002_delete_and_options_body_in_openapi():
    class Item(BaseModel):
        name: str

    app = FastAPI()

    @app.delete("/items")
    @app.options("/items")
    def items(item: Item):
        return item

    operations = app.openapi()["paths"]["/items"]
    body = operations["delete"]["requestBody"]
    assert body["required"] is True
    assert body["content"]["application/json"]["schema"]["$ref"].endswith("/Item")
    assert "requestBody" not in operations["options"]


def test_n003_webhook_post_is_documentation_only():
    app = FastAPI()

    @app.webhooks.post("invoice-paid")
    def invoice_paid(amount: int):
        return amount

    client = TestClient(app)
    schema = client.get("/openapi.json").json()
    assert "post" in schema["webhooks"]["invoice-paid"]
    assert schema["paths"] == {}
    assert client.post("/invoice-paid", params={"amount": 5}).status_code == 404


def test_n004_mounted_app_docs():
    app = FastAPI()
    billing = FastAPI()

    @app.get("/health")
    def health():
        return "ok"

    @billing.get("/invoices")
    def invoices():
        return []

    app.mount("/billing", billing)
    client = TestClient(app)
    for prefix, expected in [("", "/health"), ("/billing", "/invoices")]:
        docs = client.get(f"{prefix}/docs")
        assert docs.status_code == 200
        assert f"url: '{prefix}/openapi.json'" in docs.text
        assert set(client.get(f"{prefix}/openapi.json").json()["paths"]) == {expected}


def test_n005_frontend_navigation_by_method(tmp_path: Path):
    (tmp_path / "index.html").write_text("app shell", encoding="utf-8")
    app = FastAPI()
    app.frontend("/", directory=tmp_path, fallback="index.html")
    client = TestClient(app, headers={"Accept": "text/html"})
    page = client.get("/dashboard")
    assert (page.status_code, page.text) == (200, "app shell")
    assert client.post("/dashboard").status_code == 404


def test_n006_websocket_registration_prefix():
    async def chat(socket: WebSocket):
        await socket.accept()
        await socket.send_text("connected")
        await socket.close()

    router = APIRouter(prefix="/v1")
    router.add_api_websocket_route("/chat", chat)
    router.add_websocket_route("/plain", chat)
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)
    for path in ["/v1/chat", "/plain"]:
        with client.websocket_connect(path) as socket:
            assert socket.receive_text() == "connected"
    for path in ["/chat", "/v1/plain"]:
        with pytest.raises(WebSocketDisconnect), client.websocket_connect(path):
            pytest.fail("Unexpected WebSocket connection")


def test_n007_public_part_of_docstring():
    app = FastAPI()

    @app.get("/stock")
    def stock():
        """Current inventory.

        \f
        Internal reconciliation notes.
        """
        return []

    assert app.openapi()["paths"]["/stock"]["get"]["description"] == "Current inventory."
    assert "Internal reconciliation notes." in stock.__doc__


def test_n008_sse_string_encoding():
    app = FastAPI()

    @app.get("/events", response_class=EventSourceResponse)
    async def events():
        yield ServerSentEvent(data="ready")
        yield ServerSentEvent(raw_data="ready")

    response = TestClient(app).get("/events")
    assert response.status_code == 200
    assert response.text.splitlines() == ['data: "ready"', "", "data: ready", ""]


def test_n009_omitted_form_boolean():
    class Preferences(BaseModel):
        name: str
        subscribed: bool = True

    app = FastAPI()

    @app.post("/")
    def preferences(values: Annotated[Preferences, Form()]):
        return [values.subscribed, values.model_dump(exclude_unset=True)]

    client = TestClient(app)
    omitted = client.post("/", data={"name": "sam"})
    explicit = client.post("/", data={"name": "sam", "subscribed": "true"})
    assert omitted.json() == [True, {"name": "sam"}]
    assert explicit.json() == [True, {"name": "sam", "subscribed": True}]


def test_n010_dependency_query_parameter_as_extra():
    class Filters(BaseModel):
        model_config = ConfigDict(extra="forbid")
        limit: int

    def read_token(token: str = "guest"):
        return token

    app = FastAPI()

    @app.get("/")
    def search(filters: Annotated[Filters, Query()], token: Annotated[str, Depends(read_token)]):
        return [filters.limit, token]

    client = TestClient(app)
    assert client.get("/?limit=2").json() == [2, "guest"]
    response = client.get("/?limit=2&token=abc")
    assert response.status_code == 422
    (error,) = response.json()["detail"]
    assert (error["type"], error["loc"]) == ("extra_forbidden", ["query", "token"])


def test_n011_automatic_bytes_read_restores_position():
    async def read_prefix(file: UploadFile):
        return (await file.read(2)).decode()

    def inspect_tail(prefix: Annotated[str, Depends(read_prefix)], file: Annotated[bytes, File()]):
        return [prefix, file.decode()]

    app = FastAPI()

    @app.post("/")
    async def upload(parts: Annotated[list[str], Depends(inspect_tail)], file: UploadFile):
        return [parts, file.file.tell(), (await file.read()).decode()]

    response = TestClient(app).post("/", files={"file": ("abc.txt", b"abcdef")})
    assert response.status_code == 200
    assert response.json() == [["ab", "cdef"], 2, "cdef"]


def test_n012_optional_query_group():
    class Interval(BaseModel):
        start: int
        end: int

    app = FastAPI()

    @app.get("/")
    def interval(bounds: Annotated[Interval | None, Query()] = None):
        return bounds

    client = TestClient(app)
    empty = client.get("/")
    assert empty.status_code == 200 and empty.json() is None
    partial = client.get("/?start=1")
    assert partial.status_code == 422
    (error,) = partial.json()["detail"]
    assert (error["type"], error["loc"]) == ("missing", ["query", "end"])
    assert client.get("/?start=1&end=3").json() == {"start": 1, "end": 3}


def test_n013_late_router_operation():
    router = APIRouter()
    app = FastAPI()
    app.include_router(router, prefix="/v1")
    client = TestClient(app)
    assert "/v1/health" not in client.get("/openapi.json").json()["paths"]
    assert client.get("/v1/health").status_code == 404

    @router.get("/health")
    def health():
        return "ready"

    assert client.get("/v1/health").json() == "ready"
    assert "get" in client.get("/openapi.json").json()["paths"]["/v1/health"]


def test_n014_custom_swagger_page_title():
    default = TestClient(FastAPI(title="Inventory"))
    assert "<title>Inventory - Swagger UI</title>" in default.get("/docs").text
    app = FastAPI(title="Inventory", docs_url=None)

    @app.get("/docs", include_in_schema=False)
    def custom_docs():
        return get_swagger_ui_html(openapi_url=app.openapi_url, title=app.title)

    result = TestClient(app).get("/docs")
    assert result.status_code == 200
    assert "<title>Inventory</title>" in result.text
    assert "url: '/openapi.json'" in result.text


def test_n015_lifespan_in_testclient():
    resources = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        resources["predictor"] = "ready"
        yield
        resources.clear()

    app = FastAPI(lifespan=lifespan)

    @app.get("/prediction")
    def predict():
        return resources["predictor"]

    client = TestClient(app)
    assert resources == {}
    with client:
        assert resources == {"predictor": "ready"}
        assert client.get("/prediction").json() == "ready"
    assert resources == {}


def test_n016_catch_all_after_specific_routes(tmp_path: Path):
    (tmp_path / "index.html").write_text("React shell", encoding="utf-8")
    (tmp_path / "app.js").write_text("boot()", encoding="utf-8")
    frontend = FastAPI()
    frontend.frontend("/", directory=tmp_path, fallback="index.html")

    @frontend.get("/api/health")
    def frontend_health():
        return "healthy"

    client = TestClient(frontend, headers={"Accept": "text/html"})
    page = client.get("/network/nodes/1")
    assert (page.status_code, page.text) == (200, "React shell")
    assert client.get("/app.js").text == "boot()"
    assert client.get("/api/health").json() == "healthy"

    app = FastAPI()

    @app.get("/api/health")
    def health():
        return "healthy"

    @app.get("/{rest:path}")
    def render_app(rest: str):
        return {"frontend_path": rest}

    client = TestClient(app)
    assert client.get("/network/nodes/1").json() == {"frontend_path": "network/nodes/1"}
    assert client.get("/api/health").json() == "healthy"


def test_n017_default_response_on_programmatic_route():
    def create():
        return "created"

    app = FastAPI()
    router = APIRouter()
    responses = {201: {"description": "Created"}}
    router.add_api_route("/before", create, methods=["POST"], responses=responses)
    router.add_api_route("/after", create, methods=["POST"], responses=responses, status_code=201)
    app.include_router(router)
    paths = app.openapi()["paths"]
    assert set(paths["/before"]["post"]["responses"]) == {"200", "201"}
    assert set(paths["/after"]["post"]["responses"]) == {"201"}
    client = TestClient(app)
    assert client.post("/before").status_code == 200
    assert client.post("/after").status_code == 201


def test_n018_keywords_with_multiple_files():
    app = FastAPI()

    @app.post("/multiplefiles")
    def upload(keywords: str, files: Annotated[list[UploadFile], File()]):
        return [keywords, [file.filename for file in files]]

    client = TestClient(app)
    files = [("files", ("a.txt", b"a")), ("files", ("b.txt", b"b"))]
    wrong = client.post("/multiplefiles", data={"keywords": "key1"}, files=files)
    assert wrong.status_code == 422
    assert wrong.json()["detail"][0]["loc"] == ["query", "keywords"]
    right = client.post("/multiplefiles", params={"keywords": "key1"}, files=files)
    assert right.status_code == 200
    assert right.json() == ["key1", ["a.txt", "b.txt"]]


def assert_absent_from_corpus(pattern: str, unrelated_hits=()):
    matcher = re.compile(pattern, re.IGNORECASE)
    paths = [FASTAPI_ROOT / "pyproject.toml"]
    for folder in ["fastapi", "docs/en", "docs_src"]:
        paths.extend((FASTAPI_ROOT / folder).rglob("*"))
    hits = set()
    for path in paths:
        if path.is_file() and path.suffix.lower() not in {".png", ".jpg", ".pyc"}:
            content = path.read_text(encoding="utf-8")
            for match in matcher.finditer(content):
                line = content.count("\n", 0, match.start()) + 1
                hits.add((path.relative_to(FASTAPI_ROOT).as_posix(), line, match.group()))
    assert hits == set(unrelated_hits)


def test_n019_no_builtin_idempotency_key_replay():
    assert_absent_from_corpus(
        r"idempoten\w*|deduplicat\w*|replay[ _-]?cache",
        unrelated_hits={
            ("fastapi/telemetry/_runtime.py", 90, "deduplicate"),  # telemetry exporters
            ("docs/en/docs/release-notes.md", 508, "deduplication"),  # tracer warnings
            ("docs/en/docs/release-notes.md", 1877, "deduplicate"),  # OpenAPI security
        },
    )
    app = FastAPI()
    created = []

    @app.post("/jobs")
    def create_job():
        created.append(len(created) + 1)
        return {"job": created[-1]}

    client = TestClient(app, headers={"Idempotency-Key": "one-request"})
    assert client.post("/jobs").json() == {"job": 1}
    assert client.post("/jobs").json() == {"job": 2}
    assert created == [1, 2]


def test_n020_no_builtin_dependency_circuit_breaker():
    assert_absent_from_corpus(r"circuit[ _-]?break|half[ _-]?open|failure[ _-]?threshold")
    attempts = []

    def upstream():
        attempts.append("called")
        if len(attempts) <= 3:
            raise HTTPException(status_code=503, detail="upstream unavailable")
        return "recovered"

    app = FastAPI()

    @app.get("/")
    def read(value: Annotated[str, Depends(upstream)]):
        return value

    client = TestClient(app)
    for _ in range(3):
        assert client.get("/").status_code == 503
    recovered = client.get("/")
    assert recovered.status_code == 200
    assert recovered.json() == "recovered"
    assert len(attempts) == 4


def test_n021_multi_method_operation_ids():
    app = FastAPI()

    @app.api_route("/records", methods=["PUT", "PATCH"])
    def save(request: Request):
        return request.method

    client = TestClient(app)
    for verb in ("PUT", "PATCH"):
        assert client.request(verb, "/records").json() == verb
    with pytest.warns(UserWarning, match="Duplicate Operation ID") as captured:
        operations = app.openapi()["paths"]["/records"]
    assert set(operations) == {"patch", "put"}
    shared_id = operations["put"]["operationId"]
    assert shared_id == operations["patch"]["operationId"]
    assert shared_id in str(captured[0].message)


def test_n022_route_class_override():
    class StandardRoute(APIRoute):
        pass

    class AuditRoute(APIRoute):
        pass

    router = APIRouter(route_class=StandardRoute)

    def describe(request: Request):
        return type(request.scope["route"]).__name__

    router.add_api_route("/audit", describe, route_class_override=AuditRoute)
    router.add_api_route("/standard", describe)
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)
    assert client.get("/audit").json() == "AuditRoute"
    assert client.get("/standard").json() == "StandardRoute"


def test_n023_tax_in_put_and_patch_examples():
    # Execute fresh tutorial modules so their in-memory stores are independent.
    examples = FASTAPI_ROOT / "docs_src" / "body_updates"
    for filename, method, expected_tax in [
        ("tutorial001.py", "PUT", 10.5),
        ("tutorial002.py", "PATCH", 20.2),
    ]:
        client = TestClient(runpy.run_path(str(examples / filename))["app"])
        path = "/items/bar"
        assert client.get(path).json()["tax"] == 20.2
        result = client.request(method, path, json={"name": "new"})
        assert result.status_code == 200
        assert result.json()["tax"] == expected_tax
        stored = client.get(path).json()
        assert (stored["name"], stored["tax"]) == ("new", expected_tax)


def test_n024_openapi_range_and_validation():
    app = FastAPI()

    @app.get("/covered", responses={"4XX": {"description": "Client error"}})
    @app.get("/uncovered")
    def read(count: int):
        return count

    paths = app.openapi()["paths"]
    assert set(paths["/covered"]["get"]["responses"]) == {"200", "4XX"}
    assert "422" in paths["/uncovered"]["get"]["responses"]
    assert paths["/covered"]["get"]["responses"]["4XX"] == {"description": "Client error"}


def test_n025_password_grant_form():
    app = FastAPI()

    @app.post("/regular")
    def regular(form: Annotated[OAuth2PasswordRequestForm, Depends()]):
        return form.grant_type

    @app.post("/strict")
    def strict(form: Annotated[OAuth2PasswordRequestFormStrict, Depends()]):
        return form.grant_type

    credentials = {"username": "user", "password": "example"}
    client = TestClient(app)
    omitted = client.post("/regular", data=credentials)
    assert omitted.status_code == 200 and omitted.json() is None
    for data in [credentials, {**credentials, "grant_type": "client_credentials"}]:
        invalid = client.post("/strict", data=data)
        assert invalid.status_code == 422
        assert invalid.json()["detail"][0]["loc"] == ["body", "grant_type"]
    accepted = client.post("/strict", data={**credentials, "grant_type": "password"})
    assert accepted.json() == "password"


def test_n026_excluded_field_in_openapi():
    class Profile(BaseModel):
        name: str
        notes: str

    app = FastAPI()

    @app.get("/profile", response_model=Profile, response_model_exclude={"notes"})
    def profile():
        return {"name": "Ana", "notes": "internal"}

    assert TestClient(app).get("/profile").json() == {"name": "Ana"}
    schema = app.openapi()
    success = schema["paths"]["/profile"]["get"]["responses"]["200"]
    ref = success["content"]["application/json"]["schema"]["$ref"]
    model = schema["components"]["schemas"][ref.rsplit("/", 1)[1]]
    assert set(model["properties"]) == {"name", "notes"}
    assert "notes" in model["required"]


def test_n027_dependency_and_handler_share_background_tasks():
    events = []
    app = FastAPI()

    def schedule(tasks: BackgroundTasks):
        tasks.add_task(events.append, "dependency")
        return tasks

    @app.get("/")
    def endpoint(tasks: BackgroundTasks, original: Annotated[object, Depends(schedule)]):
        tasks.add_task(events.append, "handler")
        assert not events
        return {"shared": tasks is original}

    assert TestClient(app).get("/").json() == {"shared": True}
    assert sorted(events) == ["dependency", "handler"]


def test_n028_plain_route_openapi():
    router = APIRouter()

    async def hello(request: Request):
        return PlainTextResponse("hello")

    router.add_route("/plain", hello, methods=["GET"], include_in_schema=True)
    router.add_api_route("/api", hello, methods=["GET"], include_in_schema=True)
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)
    for path in ["/plain", "/api"]:
        response = client.get(path)
        assert (response.status_code, response.text) == (200, "hello")
    assert set(app.openapi()["paths"]) == {"/api"}


def test_n029_query_schema_extension():
    with pytest.raises(TypeError, match="unexpected keyword argument 'custom'"):
        Query(custom="value")

    app = FastAPI()

    @app.get("/")
    def search(q: Annotated[str, Query(json_schema_extra={"custom": "value"})]):
        return q

    (param,) = app.openapi()["paths"]["/"]["get"]["parameters"]
    assert (param["in"], param["name"], param["schema"]["custom"]) == ("query", "q", "value")


def test_n030_header_model_error_names():
    class Headers(BaseModel):
        retry_count: int

    class PythonNames(Headers):
        model_config = ConfigDict(loc_by_alias=False)

    app = FastAPI()

    @app.get("/default")
    def normal(values: Annotated[Headers, Header()]):
        return values.retry_count

    @app.get("/python")
    def python_names(values: Annotated[PythonNames, Header()]):
        return values.retry_count

    client = TestClient(app)
    for path, name in [("/default", "retry-count"), ("/python", "retry_count")]:
        assert client.get(path, headers={"retry-count": "3"}).json() == 3
        response = client.get(path, headers={"retry-count": "bad"})
        assert response.status_code == 422
        (error,) = response.json()["detail"]
        assert (error["type"], error["loc"]) == ("int_parsing", ["header", name])


def test_n031_null_and_omitted_embedded_body():
    app = FastAPI()

    @app.post("/")
    def update(count: Annotated[int, Body(embed=True)] = 10):
        return count

    client = TestClient(app)
    assert client.post("/", json={}).json() == 10
    null = client.post("/", json={"count": None})
    assert null.status_code == 422
    (error,) = null.json()["detail"]
    assert (error["loc"], error["input"]) == (["body", "count"], None)
    assert error["type"] == "int_type"


def test_n032_unselected_and_named_empty_files():
    app = FastAPI()

    @app.post("/")
    def upload(files: list[UploadFile]):
        return [(f.filename, f.size) for f in files]

    # Preserve filename="" on the wire, as a browser does for an unselected file.
    parts = [
        f'--form\r\nContent-Disposition: form-data; name="files"; filename="{name}"\r\n'
        "Content-Type: application/octet-stream\r\n\r\n\r\n"
        for name in ["", "blank.txt"]
    ]
    response = TestClient(app).post(
        "/",
        content=("".join(parts) + "--form--\r\n").encode(),
        headers={"Content-Type": "multipart/form-data; boundary=form"},
    )
    assert response.status_code == 200
    assert response.json() == [["blank.txt", 0]]


def test_n033_nonfinite_json_lines():
    app = FastAPI()

    @app.get("/")
    async def stream():
        yield {"values": [float("nan"), float("inf"), float("-inf"), 1.25]}

    response = TestClient(app).get("/")
    assert response.status_code == 200
    assert response.content.endswith(b"\n")
    assert response.json() == {"values": [None, None, None, 1.25]}


def test_n034_plain_text_with_quotes():
    app = FastAPI()

    @app.get("/", response_class=PlainTextResponse)
    def greeting():
        return 'Hello "World"!'

    response = TestClient(app).get("/")
    assert response.headers["content-type"].split(";")[0] == "text/plain"
    assert response.content == b'Hello "World"!'


def test_n035_download_file(tmp_path: Path):
    path = tmp_path / "stored.bin"
    path.write_bytes(b"example\x00\xff")
    app = FastAPI()

    @app.get("/download")
    def download():
        return FileResponse(path, filename="report.bin")

    response = TestClient(app).get("/download")
    assert response.status_code == 200
    assert response.content == path.read_bytes()
    assert response.headers["content-disposition"] == 'attachment; filename="report.bin"'


def test_n036_client_ip_behind_proxy():
    app = FastAPI()

    @app.get("/")
    def peer(request: Request):
        return request.client.host

    # Without server-side proxy processing the request contains the immediate peer.
    client = TestClient(app, client=("192.0.2.1", 12345))
    assert client.get("/", headers={"X-Forwarded-For": "192.0.2.2"}).json() == "192.0.2.1"
    docs = (FASTAPI_ROOT / "docs/en/docs/advanced/behind-a-proxy.md").read_text("utf-8")
    assert "**X-Forwarded-For**: The original client's IP address" in docs
    assert "`--forwarded-allow-ips` and pass the IP addresses that should be trusted" in docs


def test_n037_request_not_an_openapi_parameter():
    app = FastAPI()
    seen = []

    @app.get("/unannotated")
    def unannotated(request):
        return request

    def opaque(func):
        def wrapper(*args, **kwargs):
            return func(*args, **kwargs)

        return wrapper

    def inspect_header(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            seen.append(kwargs["request"].headers["X-Test"])
            return func(*args, **kwargs)

        return wrapper

    @app.get("/opaque")
    @opaque
    def opaque_endpoint(request: Request, term: str):
        return term

    @app.get("/preserved")
    @inspect_header
    @inspect_header
    def preserved(request: Request, term: str):
        return term

    paths = app.openapi()["paths"]
    for path, names in [
        ("/unannotated", ["request"]),
        ("/opaque", ["args", "kwargs"]),
        ("/preserved", ["term"]),
    ]:
        params = paths[path]["get"]["parameters"]
        assert [(p["in"], p["name"]) for p in params] == [("query", name) for name in names]

    response = TestClient(app).get("/preserved?term=abc", headers={"X-Test": "found"})
    assert (response.status_code, response.json()) == (200, "abc")
    assert seen == ["found", "found"]


def test_n038_model_list_query_values():
    class SortModel(BaseModel):
        field: str
        directions: list[str]

    app = FastAPI()

    @app.get("/inferred")
    def inferred(criteria: Annotated[SortModel, Depends()]):
        return criteria

    @app.get("/model")
    def query_model(criteria: Annotated[SortModel, Query()]):
        return criteria

    @app.get("/individual")
    def individual(field: str, directions: Annotated[list[str], Query()]):
        return SortModel(field=field, directions=directions)

    client = TestClient(app)
    query = "?field=id&directions=up&directions=asc"
    operations = app.openapi()["paths"]
    assert [p["name"] for p in operations["/inferred"]["get"]["parameters"]] == ["field"]
    assert "requestBody" in operations["/inferred"]["get"]
    assert client.get("/inferred" + query).status_code == 422
    for path in ["/model", "/individual"]:
        assert "requestBody" not in operations[path]["get"]
        assert client.get(path + query).json() == {"field": "id", "directions": ["up", "asc"]}


def test_n039_no_builtin_cursor_pagination():
    # Both examples implement their own offset/limit paginator in application code.
    example = "fastapi/.agents/skills/fastapi/references/dependencies.md"
    assert_absent_from_corpus(
        r"cursor[ _-]?paginat|paginat\w*.{0,40}\bcursor|next[ _-]?cursor|\bpaginator\b|"
        r"keyset|(?:continuation|page)[ _-]?token",
        unrelated_hits={(example, line, "paginator") for line in (130, 131, 162, 163)},
    )
    app = FastAPI()

    @app.get("/items")
    def items() -> list[int]:
        return [10, 20, 30]

    operation = app.openapi()["paths"]["/items"]["get"]
    assert not operation.get("parameters")
    response = TestClient(app).get("/items?cursor=20&limit=1")
    assert response.json() == [10, 20, 30]
    assert "link" not in response.headers


def test_n040_no_builtin_dead_letter_queue():
    assert_absent_from_corpus(r"dead[ _-]?letter|\bdlq\b|retry[ _-]?(?:queue|background)|requeue")
    attempts = []
    app = FastAPI()

    def fail():
        attempts.append("called")
        raise RuntimeError("delivery failed")

    @app.post("/")
    def submit(tasks: BackgroundTasks):
        tasks.add_task(fail)
        return "scheduled"

    with pytest.raises(RuntimeError, match="delivery failed"):
        TestClient(app).post("/")
    assert attempts == ["called"]


def test_n041_empty_router_path():
    router = APIRouter()

    @router.get("")
    def index():
        return "index"

    app = FastAPI()
    with pytest.raises(FastAPIError, match="Prefix and path cannot be both empty"):
        app.include_router(router)
    app.include_router(router, prefix="/reports")
    response = TestClient(app).get("/reports", follow_redirects=False)
    assert (response.status_code, response.json()) == (200, "index")


def test_n042_slash_redirect_owner():
    router = APIRouter(redirect_slashes=False)

    @router.post("/submit/")
    def submit():
        return "received"

    for app, expected in [(FastAPI(), 307), (FastAPI(redirect_slashes=False), 404)]:
        app.include_router(router)
        client = TestClient(app)
        result = client.post("/submit", follow_redirects=False)
        assert result.status_code == expected
        if expected == 307:
            assert result.headers["location"].endswith("/submit/")
        assert client.post("/submit/").json() == "received"


def test_n043_websocket_validation_close():
    app = FastAPI()

    @app.websocket("/live")
    async def live(socket: WebSocket, room: int):
        await socket.accept()
        await socket.send_json(room)

    client = TestClient(app)
    with pytest.raises(WebSocketDisconnect) as caught, client.websocket_connect("/live?room=bad"):
        pytest.fail("Invalid room accepted")
    assert caught.value.code == 1008
    (error,) = caught.value.reason
    assert (error["type"], error["loc"]) == ("int_parsing", ["query", "room"])
    with client.websocket_connect("/live?room=7") as socket:
        assert socket.receive_json() == 7


def test_n044_options_preflight_dispatch():
    app = FastAPI()
    origin = "https://example.org"
    app.add_middleware(CORSMiddleware, allow_origins=[origin], allow_methods=["POST"])
    calls = []

    @app.options("/items")
    def options():
        calls.append("options")
        return {"handled": True}

    client = TestClient(app)
    preflight = client.options(
        "/items", headers={"Origin": origin, "Access-Control-Request-Method": "POST"}
    )
    assert preflight.status_code == 200
    assert preflight.headers["access-control-allow-methods"] == "POST"
    assert calls == []
    ordinary = client.options("/items", headers={"Origin": origin})
    assert ordinary.json() == {"handled": True}
    assert calls == ["options"]


def test_n045_sse_retry_interval():
    app = FastAPI()

    @app.get("/events", response_class=EventSourceResponse)
    async def stream():
        yield ServerSentEvent(data=1, retry=0)
        yield ServerSentEvent(data=2, retry=2500)

    response = TestClient(app).get("/events")
    assert [line for line in response.text.splitlines() if line.startswith("retry:")] == [
        "retry: 0",
        "retry: 2500",
    ]
    with pytest.raises(ValueError):
        ServerSentEvent(retry=-1)
    docs = (FASTAPI_ROOT / "fastapi/sse.py").read_text("utf-8")
    assert "reconnection time in **milliseconds**" in docs


def test_n046_encoder_sqlalchemy_keys():
    obj = {"name": "Ana", "_salary": 100, "_other": 1}
    assert jsonable_encoder(obj) == {"name": "Ana", "_other": 1}
    assert jsonable_encoder(obj, sqlalchemy_safe=False) == obj


def test_n047_duplicate_header_values():
    app = FastAPI()

    @app.get("/")
    def tokens(x_token: Annotated[list[str], Header()]):
        return x_token

    result = TestClient(app).get("/", headers=[("x-token", "one"), ("x-token", "two")])
    assert result.status_code == 200
    assert sorted(result.json()) == ["one", "two"]


def test_n048_deprecate_one_verb():
    app = FastAPI()

    @app.delete("/items", deprecated=True)
    def remove():
        return "deleted"

    @app.get("/items")
    def list_items():
        return []

    operations = app.openapi()["paths"]["/items"]
    assert operations["delete"]["deprecated"] is True
    assert not operations["get"].get("deprecated")
    assert TestClient(app).delete("/items").json() == "deleted"


def test_n049_json_without_content_type():
    for app, expected in [(FastAPI(), False), (FastAPI(strict_content_type=False), True)]:

        @app.post("/")
        def accept(payload: dict):
            return payload

        client = TestClient(app)
        response = client.post("/", content=b'{"key":1}')
        assert "content-type" not in response.request.headers
        if expected:
            assert response.json() == {"key": 1}
        else:
            assert response.json()["detail"][0]["type"] == "dict_type"
        assert client.post("/", json={"key": 1}).json() == {"key": 1}


def test_n050_frontend_missing_directory(monkeypatch, tmp_path):
    missing = tmp_path / "dist"
    monkeypatch.setenv("FASTAPI_ENV", "development")
    with pytest.warns(UserWarning, match="does not exist"):
        FastAPI().frontend("/", directory=missing)
    monkeypatch.setenv("FASTAPI_ENV", "production")
    with pytest.raises(RuntimeError, match="does not exist"):
        FastAPI().frontend("/", directory=missing)


def test_n051_discriminated_contact_form():
    module = runpy.run_path(str(FASTAPI_ROOT / "docs_src/request_form_models/tutorial006.py"))
    client = TestClient(module["app"])
    empty = client.post("/contacts/")
    assert empty.status_code == 200 and empty.json() is None
    for contact in [{"kind": "person", "name": "Ada"}, {"kind": "company", "company_name": "ACME"}]:
        assert client.post("/contacts/", data=contact).json() == contact
    wrong = client.post("/contacts/", data={"kind": "company", "name": "Ada"})
    (error,) = wrong.json()["detail"]
    assert error["loc"][-1] == "company_name" and error["type"] == "missing"


def test_n052_status_of_generated_streams():
    app = FastAPI()

    def accepted(response: Response):
        response.status_code = 202

    for path, options in [("/jsonl", {}), ("/sse", {"response_class": EventSourceResponse})]:

        @app.post(path, status_code=201, **options)
        @app.post(path + "/override", status_code=201, dependencies=[Depends(accepted)], **options)
        async def stream():
            yield 7

    client = TestClient(app)
    for path, media in [("/jsonl", "application/jsonl"), ("/sse", "text/event-stream")]:
        for suffix, status in [("", 201), ("/override", 202)]:
            result = client.post(path + suffix)
            assert result.status_code == status
            assert result.headers["content-type"].startswith(media)
            assert "7" in result.text


def test_n053_body_read_before_route_selection():
    calls = []
    for early_read in [False, True]:
        app = FastAPI(max_body_size=5)
        calls.clear()

        @app.post("/upload", max_body_size=10)
        async def upload(request: Request):
            calls.append("upload")
            return len(await request.body())

        if early_read:

            @app.middleware("http")
            async def read_first(request, call_next):
                await request.body()
                return await call_next(request)

        response = TestClient(app).post("/upload", content=b"123456")
        if early_read:
            assert response.status_code == 413 and calls == []
        else:
            assert response.json() == 6 and calls == ["upload"]


def test_n054_schema_flag_on_model_fields():
    for marker in [Query, Header, Cookie]:

        class Fields(BaseModel):
            visible: str = "yes"
            hidden: str = marker("secret", include_in_schema=False)

        app = FastAPI()

        @app.get("/model")
        def grouped(fields: Annotated[Fields, marker()]):
            return fields

        @app.get("/individual")
        def individual(
            visible: Annotated[str, marker()],
            hidden: Annotated[str, marker(include_in_schema=False)],
        ):
            return [visible, hidden]

        paths = app.openapi()["paths"]
        for path, names in [("/model", {"visible", "hidden"}), ("/individual", {"visible"})]:
            params = paths[path]["get"]["parameters"]
            assert {p["name"] for p in params} == names
            assert {p["in"] for p in params} == {marker.__name__.lower()}


def test_n055_exclude_null_model_response():
    class Item(BaseModel):
        name: str
        tax: float | None = None

    app = FastAPI()

    @app.post("/", response_model=Item, response_model_exclude_none=True)
    def create(item: Item):
        return item

    client = TestClient(app)
    for data in [{"name": "A"}, {"name": "A", "tax": None}]:
        assert client.post("/", json=data).json() == {"name": "A"}
    assert client.post("/", json={"name": "A", "tax": 0}).json() == {"name": "A", "tax": 0}


def test_n056_named_request_cookie():
    app = FastAPI()

    @app.get("/")
    def session(sessionKey: Annotated[str | None, Cookie()] = None):
        return {"session": sessionKey}

    @app.get("/all")
    def all_cookies(request: Request):
        return request.cookies

    client = TestClient(app)
    assert client.get("/?sessionKey=query", headers={"sessionKey": "header"}).json() == {
        "session": None
    }
    client.cookies.set("sessionKey", "cookie")
    client.cookies.set("language", "en")
    assert client.get("/all").json() == {"sessionKey": "cookie", "language": "en"}
    assert client.get("/?sessionKey=query", headers={"sessionKey": "header"}).json() == {
        "session": "cookie"
    }


def test_n057_swagger_sections():
    app = FastAPI()

    @app.get("/orders", tags=["Sales"])
    @app.post("/orders", tags=["Sales"])
    @app.get("/users", tags=["Accounts"])
    def handle():
        return "ok"

    paths = app.openapi()["paths"]
    assert paths["/orders"]["get"]["tags"] == paths["/orders"]["post"]["tags"] == ["Sales"]
    assert paths["/users"]["get"]["tags"] == ["Accounts"]


def test_n058_conditionally_register_one_route():
    flag = {}
    for enabled in [False, True]:
        flag["enabled"] = enabled
        router = APIRouter()

        @router.get("/always")
        def always():
            return "always"

        if enabled:

            @router.get("/extra")
            def extra():
                return "extra"

        @router.get("/hidden", include_in_schema=False)
        def hidden():
            return "hidden"

        def require_enabled():
            if not flag["enabled"]:
                raise HTTPException(404, "disabled")

        @router.get("/guarded", dependencies=[Depends(require_enabled)])
        def guarded():
            return "guarded"

        app = FastAPI()
        app.include_router(router)
        client = TestClient(app)
        assert client.get("/always").json() == "always"
        paths = app.openapi()["paths"]
        assert client.get("/extra").status_code == (200 if enabled else 404)
        assert ("/extra" in paths) == enabled
        guarded_response = client.get("/guarded")
        assert "/guarded" in paths
        assert guarded_response.status_code == (200 if enabled else 404)
        assert guarded_response.json() == ("guarded" if enabled else {"detail": "disabled"})
        assert "/hidden" not in paths and client.get("/hidden").json() == "hidden"


def test_n059_no_method_override_header():
    assert_absent_from_corpus(
        r"method[ _-]?override|override[ _-]?method|http[ _-]?method[ _-]?tunnel"
    )
    app = FastAPI()

    @app.post("/items")
    @app.delete("/items")
    def method(request: Request):
        return request.method

    client = TestClient(app)
    assert client.post("/items", headers={"X-HTTP-Method-Override": "DELETE"}).json() == "POST"
    assert client.delete("/items").json() == "DELETE"


def test_n060_no_negotiated_json_digest():
    assert_absent_from_corpus(
        r"(?:want[ _-]?)?(?:content|repr)[ _-]?digest|want[ _-]?digest|content[ _-]?md5"
    )
    app = FastAPI()

    @app.get("/items")
    def items():
        return [1, 2]

    result = TestClient(app).get("/items", headers={"Want-Content-Digest": "sha-256=10"})
    assert result.json() == [1, 2]
    assert "content-digest" not in result.headers


def test_n061_include_response_descriptions():
    router = APIRouter()

    @router.get("/item", responses={409: {"description": "Item conflict"}})
    def item():
        return "ok"

    app = FastAPI()
    app.include_router(
        router, responses={409: {"description": "Generic conflict"}, 410: {"description": "Gone"}}
    )
    responses = app.openapi()["paths"]["/item"]["get"]["responses"]
    assert responses["409"] == {"description": "Item conflict"}
    assert responses["410"] == {"description": "Gone"}


def test_n062_included_lifespan_state():
    @asynccontextmanager
    async def outer(app):
        yield {"owner": "app", "outer": 1}

    @asynccontextmanager
    async def inner(app):
        yield {"owner": "router", "inner": 2}

    router = APIRouter(lifespan=inner)

    @router.get("/")
    def state(request: Request):
        return [request.state.owner, request.state.outer, request.state.inner]

    app = FastAPI(lifespan=outer)
    app.include_router(router)
    with TestClient(app) as client:
        assert client.get("/").json() == ["app", 1, 2]


def test_n063_prefix_parameter_location():
    router = APIRouter()

    @router.get("/users/{user}")
    def lookup(team: str, user: str):
        return [team, user]

    app = FastAPI()
    app.include_router(router, prefix="/{team}")
    params = app.openapi()["paths"]["/{team}/users/{user}"]["get"]["parameters"]
    assert {p["name"]: p["in"] for p in params} == {"team": "path", "user": "path"}
    assert TestClient(app).get("/red/users/sam?team=blue").json() == ["red", "sam"]


def test_n064_router_response_class_priority():
    from fastapi.responses import HTMLResponse, JSONResponse

    router = APIRouter(default_response_class=PlainTextResponse)

    @router.get("/plain")
    def plain():
        return "ok"

    @router.get("/html", response_class=HTMLResponse)
    def html():
        return "ok"

    app = FastAPI()
    app.include_router(router, default_response_class=JSONResponse)
    client = TestClient(app)
    assert client.get("/plain").headers["content-type"].split(";")[0] == "text/plain"
    assert client.get("/html").headers["content-type"].split(";")[0] == "text/html"


def test_n065_basic_realm_challenge():
    from fastapi.security import HTTPBasic

    app = FastAPI()

    @app.get("/", dependencies=[Depends(HTTPBasic(realm="inventory"))])
    def inventory():
        return []

    response = TestClient(app).get("/")
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == 'Basic realm="inventory"'


def test_n066_custom_encoder_subclass():
    class Parent:
        pass

    class Child(Parent):
        pass

    encoders = {Parent: lambda obj: "parent"}
    assert jsonable_encoder(Child(), custom_encoder=encoders) == "parent"
    encoders[Child] = lambda obj: "child"
    assert jsonable_encoder(Child(), custom_encoder=encoders) == "child"


def test_n067_additional_response_media_type():
    app = FastAPI()

    class Error(BaseModel):
        reason: str

    @app.get("/", response_class=Response, responses={500: {"model": Error}})
    def read():
        return Response()

    responses = app.openapi()["paths"]["/"]["get"]["responses"]
    assert "content" not in responses["200"]
    assert responses["500"]["content"] == {
        "application/json": {"schema": {"$ref": "#/components/schemas/Error"}}
    }


def test_n068_http_exception_header():
    app = FastAPI()

    @app.get("/")
    def unavailable():
        raise HTTPException(503, "maintenance", headers={"Retry-After": "30"})

    response = TestClient(app).get("/")
    assert response.headers["retry-after"] == "30"
    assert (response.status_code, response.json()) == (503, {"detail": "maintenance"})


def test_n069_validate_omitted_query_default():
    app = FastAPI()

    @app.get("/ordinary")
    def ordinary(count: Annotated[int, Query(gt=0)] = 0):
        return count

    @app.get("/checked")
    def checked(count: Annotated[int, Query(gt=0, validate_default=True)] = 0):
        return count

    client = TestClient(app)
    assert client.get("/ordinary").json() == 0
    response = client.get("/checked")
    assert response.status_code == 422
    assert response.json()["detail"][0]["type"] == "greater_than"
    assert client.get("/checked?count=1").json() == 1


def test_n070_websocket_key_header():
    from fastapi.security import APIKeyHeader
    from starlette.testclient import WebSocketDenialResponse

    app = FastAPI()

    @app.websocket("/socket")
    async def socket(ws: WebSocket, key: str = Depends(APIKeyHeader(name="X-Key"))):
        await ws.accept()
        await ws.send_text(key)
        await ws.close()

    client = TestClient(app)
    with client.websocket_connect("/socket", headers={"X-Key": "alpha"}) as ws:
        assert ws.receive_text() == "alpha"
    with pytest.raises(WebSocketDenialResponse) as denied, client.websocket_connect("/socket"):
        pass
    assert denied.value.status_code == 401


def test_n071_ordered_query_aliases():
    from pydantic import AliasChoices

    app = FastAPI()

    @app.get("/")
    def read(page: Annotated[int, Query(validation_alias=AliasChoices("new", "old"))]):
        return page

    client = TestClient(app)
    assert client.get("/?old=3").json() == 3
    assert client.get("/?old=3&new=8").json() == 8


def test_n072_dependency_concurrency_values():
    def resource():
        return 1

    for invalid in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="positive integer or None"):
            Depends(resource, max_concurrency=invalid)
    assert Depends(resource, max_concurrency=None).max_concurrency is None
    assert Depends(resource, max_concurrency=1).max_concurrency == 1


def test_n073_two_models_share_query_field():
    from pydantic import Field

    class Lower(BaseModel):
        limit: int = Field(gt=0)

    class Upper(BaseModel):
        limit: int = Field(le=5)

    app = FastAPI()

    @app.get("/")
    def read(lower: Annotated[Lower, Query()], upper: Annotated[Upper, Query()]):
        return [lower.limit, upper.limit]

    client = TestClient(app)
    assert client.get("/?limit=3").json() == [3, 3]
    assert client.get("/?limit=0").json()["detail"][0]["type"] == "greater_than"
    assert client.get("/?limit=6").json()["detail"][0]["type"] == "less_than_equal"
    assert [p["name"] for p in app.openapi()["paths"]["/"]["get"]["parameters"]] == ["limit"]


def test_n074_included_static_mount(tmp_path: Path):
    from fastapi.staticfiles import StaticFiles

    (tmp_path / "bar").write_text("asset", encoding="utf-8")
    router = APIRouter()
    router.mount("/static", StaticFiles(directory=tmp_path), name="static")

    @router.get("/lookup")
    def lookup(request: Request):
        return request.url_for("static", path="/bar").path

    app = FastAPI()
    app.include_router(router, prefix="/v1")
    assert str(app.url_path_for("static", path="/bar")) == "/v1/static/bar"
    assert TestClient(app).get("/v1/static/bar").text == "asset"
    assert TestClient(app).get("/v1/lookup").json() == "/v1/static/bar"
    direct = FastAPI()
    direct.mount("/v1/static", StaticFiles(directory=tmp_path), name="static")
    assert str(direct.url_path_for("static", path="/bar")) == "/v1/static/bar"
    assert TestClient(direct).get("/v1/static/bar").text == "asset"


def test_n075_swagger_schema_fetch():
    app = FastAPI(openapi_url="/spec.json")
    client = TestClient(app, follow_redirects=False)
    docs = client.get("/docs")
    assert docs.status_code == 200 and "location" not in docs.headers
    assert "url: '/spec.json'" in docs.text
    assert client.get("/spec.json").json()["info"]["title"] == app.title
    assert docs.headers["content-type"].startswith("text/html")
    assert "url: '/openapi.json'" in TestClient(FastAPI()).get("/docs").text


def test_n076_body_validation_order():
    from pydantic import field_validator

    calls = []

    class Payload(BaseModel):
        size: int

        @field_validator("size", mode="before")
        @classmethod
        def check_size(cls, value):
            calls.append("validate")
            return value

    async def observe(request: Request):
        calls.append(await request.json())

    app = FastAPI()

    @app.post("/", dependencies=[Depends(observe)])
    def read(body: Payload):
        return body.size

    client = TestClient(app)
    assert client.post("/", json={"size": "wrong"}).status_code == 422
    assert calls == [{"size": "wrong"}, "validate"]


def test_n077_hyphenated_query_model_field():
    from pydantic import Field

    class Input(BaseModel):
        a: str = Field(alias="your-name")

    app = FastAPI()

    @app.get("/")
    def hello(inp: Annotated[Input, Query()]):
        return inp.a

    @app.get("/direct")
    def direct(a: Annotated[str, Query(alias="your-name")]):
        return a

    assert TestClient(app).get("/?your-name=amin").json() == "amin"
    (param,) = app.openapi()["paths"]["/"]["get"]["parameters"]
    assert (param["in"], param["name"]) == ("query", "your-name")
    assert TestClient(app).get("/direct?your-name=amin").json() == "amin"


def test_n078_single_integer_json_object():
    app = FastAPI()

    @app.post("/")
    def run(process_id: Annotated[int, Body(embed=True)]):
        return process_id

    @app.post("/original")
    def original(process_id: int):
        return process_id

    client = TestClient(app)
    assert client.post("/", json={"process_id": 16}).json() == 16
    assert client.post("/", json=16).json()["detail"][0]["loc"] == ["body", "process_id"]
    assert client.post("/original", json={"process_id": 16}).json()["detail"][0]["loc"] == [
        "query",
        "process_id",
    ]
    assert client.post("/original?process_id=16").json() == 16


def test_n079_no_early_data_rejection():
    assert_absent_from_corpus(r"early[ _-]data|reject_early_data")
    app = FastAPI()
    calls = []

    @app.post("/")
    def create():
        calls.append("created")
        return len(calls)

    response = TestClient(app).post("/", headers={"Early-Data": "1"})
    assert response.status_code == 200
    assert response.json() == 1 and calls == ["created"]


def test_n080_no_minimal_return_preference():
    assert_absent_from_corpus(r"return\s*=\s*minimal|prefer_return_minimal")
    app = FastAPI()

    @app.post("/", status_code=201)
    def create():
        return {"id": 7}

    response = TestClient(app).post("/", headers={"Prefer": "return=minimal"})
    assert response.json() == {"id": 7}
    assert response.status_code == 201 and "preference-applied" not in response.headers
