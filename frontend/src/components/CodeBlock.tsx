import { useState } from "react";

/** A code sample with a copy button and a one-line label saying what it is. */
export function CodeBlock({ label, code }: { label: string; code: string }) {
  const [copied, setCopied] = useState(false);

  async function copy() {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      // clipboard can be blocked (insecure origin, permissions); the code is still selectable
    }
  }

  return (
    <div className="codeblock">
      <div className="codeblock-head">
        <span>{label}</span>
        <button className="chip" onClick={copy}>
          {copied ? "Copied" : "Copy"}
        </button>
      </div>
      <pre>
        <code>{code}</code>
      </pre>
    </div>
  );
}
