"""로컬 웹 서버. 기상청 호출은 서버에서만 하므로 인증키가 브라우저로 가지 않는다."""
from __future__ import annotations

import logging
from datetime import datetime

from fastapi import FastAPI, Query
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from ..config import PROJECT_ROOT, load_yaml
from ..control.loop import SENSOR_CONTROLLERS
from ..control.simple import CONTROLLERS as SIMPLE_CONTROLLERS
from ..mapping.convert import MappingParams, mapping_dict
from ..physics.model import robot_config
from ..physics.poses import POSTURES
from ..physics.runner import run_scenario
from ..scenes.base import load_scene
from ..scenes.layout import robot_layout
from ..weather.provider import ProviderError
from ..weather.scenario import MODES, make_scenario
from ..weather.service import UnsupportedRegion, WeatherService

# httpx는 INFO 수준에서 요청 URL(serviceKey 포함)을 로그에 남기므로 막는다.
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

WEB_DIR = PROJECT_ROOT / "web"
DESIGNS = ("awning",)               # 기본 설계와 나란히 볼 수 있는 설계안
CONTROLLERS = SIMPLE_CONTROLLERS + SENSOR_CONTROLLERS


def create_app(service: WeatherService | None = None) -> FastAPI:
    svc = service or WeatherService.from_config()
    params = MappingParams.from_config()
    robot_cfg = load_yaml("robot.yaml")
    app = FastAPI(title="canopy_sim")

    @app.get("/api/regions")
    def regions():
        return [{"id": r.id, "name": r.name, "polygons": r.polygons, "provider": r.provider} for r in svc.regions]

    @app.get("/api/weather")
    def weather(lat: float = Query(..., ge=-90, le=90), lon: float = Query(..., ge=-180, le=180),
                time: datetime | None = None):
        try:
            res = svc.get(lat, lon, time)
        except UnsupportedRegion as e:
            return JSONResponse(status_code=422, content={"ok": False, "error": str(e)})
        except ProviderError as e:
            return JSONResponse(status_code=502, content={"ok": False, "error": str(e)})
        return {"ok": True, **res.to_dict(), **mapping_dict(res.state, params)}

    @app.get("/api/scenario")
    def scenario(lat: float = Query(..., ge=-90, le=90), lon: float = Query(..., ge=-180, le=180),
                 mode: str = Query("api"), seed: int | None = Query(None, ge=0, lt=2**31),
                 spread: float | None = Query(None, ge=0, le=1),
                 duration: float = Query(60.0, gt=0, le=600), dt: float = Query(0.1, ge=0.02, le=1.0),
                 time: datetime | None = None,
                 wind_speed: float | None = Query(None, ge=0, le=20), wind_dir: float | None = Query(None, ge=0, le=360),
                 precip: float | None = Query(None, ge=0, le=50)):
        """에피소드 날씨 + 바람 시계열. 3D 화면은 이 값을 재생만 한다(직접 날씨를 만들지 않음)."""
        if mode not in MODES:
            return JSONResponse(status_code=422, content={"ok": False, "error": f"mode는 {MODES} 중 하나"})
        try:
            sc = make_scenario(mode, seed, lat, lon, time, service=svc, spread=spread,
                               overrides={"wind_speed_ms": wind_speed, "wind_dir_deg": wind_dir, "precip_mm_h": precip})
        except UnsupportedRegion as e:
            return JSONResponse(status_code=422, content={"ok": False, "error": str(e)})
        except ProviderError as e:
            return JSONResponse(status_code=502, content={"ok": False, "error": str(e)})
        series = sc.series(duration, dt)
        k = params.wind_height_factor           # 캐노피 높이 바람 = 10m 바람 × k (2단계 변환)
        series["u_canopy"] = [round(x * k, 4) for x in series["u"]]
        series["v_canopy"] = [round(x * k, 4) for x in series["v"]]
        series["w_canopy"] = [round(x * k, 4) for x in series["w"]]
        return {"ok": True, "mode": sc.mode, "seed": sc.seed, "state": sc.state.to_dict(),
                "is_real": sc.state.is_real, "provider": sc.provider,
                "fallback_used": sc.fallback_used, "fallback_reason": sc.fallback_reason,
                "wind": sc.wind_info(), "series": series,
                **mapping_dict(sc.state, params)}

    @app.get("/api/sim")
    def sim(lat: float = Query(..., ge=-90, le=90), lon: float = Query(..., ge=-180, le=180),
            mode: str = Query("api"), seed: int | None = Query(None, ge=0, lt=2**31),
            spread: float | None = Query(None, ge=0, le=1), time: datetime | None = None,
            wind_speed: float | None = Query(None, ge=0, le=20), wind_dir: float | None = Query(None, ge=0, le=360),
            precip: float | None = Query(None, ge=0, le=50),
            duration: float = Query(60.0, gt=0, le=120), controller: str = Query("rain_facing"),
            pitch: float = Query(0.0, ge=-30, le=30), roll: float = Query(0.0, ge=-30, le=30),
            tilt_motor: str | None = Query(None), variant: str | None = Query(None),
            posture: str | None = Query(None), facing: float = Query(90.0, ge=-360, le=360)):
        """같은 날씨 시나리오(/api/scenario와 같은 인자)로 MuJoCo 물리를 돌린 결과. 화면은 이 결과를 재생만 한다."""
        if mode not in MODES:
            return JSONResponse(status_code=422, content={"ok": False, "error": f"mode는 {MODES} 중 하나"})
        if variant is not None and variant not in DESIGNS:
            return JSONResponse(status_code=422, content={"ok": False, "error": f"variant는 {DESIGNS} 중 하나"})
        if controller not in CONTROLLERS:
            return JSONResponse(status_code=422, content={"ok": False, "error": f"controller는 {CONTROLLERS} 중 하나"})
        if posture is not None and posture not in POSTURES + ("sequence",):
            return JSONResponse(status_code=422, content={"ok": False, "error": f"posture는 {POSTURES + ('sequence',)} 중 하나"})
        if tilt_motor is not None and tilt_motor not in robot_cfg["motors"]:
            return JSONResponse(status_code=422, content={"ok": False, "error": f"tilt_motor는 {list(robot_cfg['motors'])} 중 하나"})
        try:
            sc = make_scenario(mode, seed, lat, lon, time, service=svc, spread=spread,
                               overrides={"wind_speed_ms": wind_speed, "wind_dir_deg": wind_dir, "precip_mm_h": precip})
        except UnsupportedRegion as e:
            return JSONResponse(status_code=422, content={"ok": False, "error": str(e)})
        except ProviderError as e:
            return JSONResponse(status_code=502, content={"ok": False, "error": str(e)})
        res = run_scenario(sc, duration, controller, pitch, roll, tilt_motor,
                           posture=posture, facing_deg=facing, seed=sc.seed or 0, variant=variant)
        return {"ok": True, "mode": sc.mode, "seed": sc.seed, "is_real": sc.state.is_real, **res}

    @app.get("/api/scene")
    def scene(name: str | None = None, variant: str | None = None):
        """장면(지면·장애물)과 로봇·사람 배치(가정값). 화면은 이것을 그리기만 한다."""
        if variant is not None and variant not in DESIGNS:
            return JSONResponse(status_code=422, content={"ok": False, "error": f"variant는 {DESIGNS} 중 하나"})
        try:
            sc, layout = load_scene(name), robot_layout(robot_config(variant))
        except ValueError as e:
            return JSONResponse(status_code=422, content={"ok": False, "error": str(e)})
        return {"ok": True, "scene": sc.describe(), **layout}

    vendor = WEB_DIR / "node_modules"
    if (vendor / "leaflet" / "dist").is_dir():
        app.mount("/vendor/leaflet", StaticFiles(directory=vendor / "leaflet" / "dist"), name="leaflet")
    if (vendor / "three").is_dir():
        app.mount("/vendor/three", StaticFiles(directory=vendor / "three"), name="three")
    app.mount("/", StaticFiles(directory=WEB_DIR / "public", html=True), name="web")
    return app
