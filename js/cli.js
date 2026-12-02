#!/usr/bin/env node
// neurz command line (npm): print every step of a run; `neurz gui` opens the desktop app.
import { spawnSync } from "node:child_process";
import { CNN_CLASSES, MODELS, run, version } from "./index.js";

const args = process.argv.slice(2);
const VERSION_FLAGS = new Set(["-v", "-V", "--version", "--Version", "-version", "--v", "--V"]);

function help() {
  console.log(`neurz ${version}

  neurz models                 list the models
  neurz run <model>            print every step (rnn, lstm, gru, cnn)
  neurz run cnn --sample S     S = ${CNN_CLASSES.join(" | ")}
  neurz gui                    open the desktop app (needs: pip install neurz)
  neurz -v | -V | --version`);
}

if (args.some((a) => VERSION_FLAGS.has(a))) {
  console.log(`neurz ${version}`);
} else if (args[0] === "models") {
  for (const m of MODELS) console.log(m);
} else if (args[0] === "run" && MODELS.includes(args[1])) {
  const i = args.indexOf("--sample");
  const sample = i > 0 ? args[i + 1] : "plus";
  if (!CNN_CLASSES.includes(sample)) {
    console.error(`unknown sample: ${sample}`);
    process.exit(2);
  }
  const res = run(args[1], { sample });
  res.steps.forEach((s, k) => console.log(`${String(k + 1).padStart(3)}  ${s.phase.padEnd(18)} ${s.formula}`));
} else if (args[0] === "gui") {
  for (const py of process.platform === "win32" ? ["py", "python"] : ["python3", "python"]) {
    const r = spawnSync(py, ["-m", "neurz"], { stdio: "inherit" });
    if (!r.error) process.exit(r.status ?? 0);
  }
  console.error("Python neurz not found: pip install neurz");
  process.exit(1);
} else {
  help();
}
