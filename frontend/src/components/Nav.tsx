import { NavLink } from "react-router-dom";
import { useServerState } from "../hooks";

export function Nav() {
  const server = useServerState();

  const status =
    server.kind === "down"
      ? { cls: "down", text: "live server offline · examples only" }
      : server.kind === "ready"
        ? { cls: "up", text: `live server ready · ${server.health.device.toUpperCase()}` }
        : server.kind === "loading"
          ? { cls: "loading", text: "live server loading models…" }
          : { cls: "loading", text: "checking live server…" };

  return (
    <header className="nav">
      <div className="nav-inner">
        <NavLink to="/" className="brand">
          <span className="brand-mark" aria-hidden="true" />
          Speculative Decoding
        </NavLink>
        <nav className="nav-links">
          <NavLink to="/" end>
            Home
          </NavLink>
          <NavLink to="/playground">Try it live</NavLink>
          <NavLink to="/use">Use it</NavLink>
          <NavLink to="/theory">Theory</NavLink>
          <NavLink to="/lab">Lab guide</NavLink>
        </nav>
        <span className={`status status-${status.cls}`}>
          <span className="status-dot" aria-hidden="true" />
          {status.text}
        </span>
      </div>
    </header>
  );
}
