import { Routes, Route, Navigate } from "react-router-dom";
import { Nav } from "./components/Nav";
import { Home } from "./pages/Home";
import { Theory } from "./pages/Theory";
import { Playground } from "./pages/Playground";
import { Lab } from "./pages/Lab";
import { UseIt } from "./pages/UseIt";

export function App() {
  return (
    <>
      <Nav />
      <main className="main">
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/theory" element={<Theory />} />
          <Route path="/playground" element={<Playground />} />
          <Route path="/lab" element={<Lab />} />
          <Route path="/use" element={<UseIt />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </main>
      <footer className="footer">
        <span>
          Small model Qwen2.5-0.5B-Instruct guesses for big model Qwen2.5-1.5B-Instruct, through
          Transformers <code>assistant_model</code>. Every number is measured from a real run, never
          simulated; recorded examples are labelled as such. Code: MIT License. Teaching content:
          CC BY 4.0.
        </span>
      </footer>
    </>
  );
}
