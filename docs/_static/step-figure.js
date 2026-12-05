// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// The tutorials' step figures (docs/_ext/step_figure.py): stills that a
// figure script drew from the page's own code, one shown at a time. This
// file draws nothing; it shows one still, says what it shows, and moves to
// the next. A figure runs once while it is in view, and its buttons pause
// it and step through it. A reader who asks for reduced motion is shown the
// key still, the one that stands for the run, and the figure never moves by
// itself. Without this script the page shows the key still alone. The model
// functions at the top are pure; tests/test_step_figure.py runs them under
// Node.
"use strict";

(function () {
  const STEP_MS = 1600;

  // ── Model ──────────────────────────────────────────────────────────────

  function clampStep(k, count) {
    return Math.max(0, Math.min(count - 1, k));
  }

  // The still a figure shows first: the key still under reduced motion,
  // else the first, from which it runs.
  function firstStep(data, reduced) {
    return reduced ? data.key : 0;
  }

  // The still after *k* while the figure runs, or null at the end of the run.
  function following(k, count) {
    return k + 1 < count ? k + 1 : null;
  }

  // What the line under the figure says at still *k*: where the run is and
  // the still's description.
  function line(data, k) {
    const step = data.steps[k];
    return { head: `Step ${k + 1} of ${data.steps.length}: `, text: step.desc || step.title };
  }

  const api = { STEP_MS, clampStep, firstStep, following, line };
  if (typeof module === "object" && module.exports) module.exports = api;
  if (typeof document === "undefined") return;

  // ── Playback ───────────────────────────────────────────────────────────

  function button(text, onclick) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "sf-button";
    b.textContent = text;
    b.onclick = onclick;
    return b;
  }

  function attr(e, name, value) {
    if (e.getAttribute(name) === value) return;
    if (value === null) e.removeAttribute(name);
    else e.setAttribute(name, value);
  }

  function mount(figure) {
    const data = JSON.parse(figure.querySelector("script.step-figure-data").textContent);
    const stills = Array.from(figure.querySelectorAll(".step-still"));
    const count = stills.length;
    if (count !== data.steps.length) return;
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)");

    const status = document.createElement("p");
    status.className = "step-figure-status";
    status.setAttribute("role", "status");
    status.setAttribute("aria-live", "off");
    const bar = document.createElement("div");
    bar.className = "step-figure-controls";
    const toggle = button("Play", () => {
      touched = true;
      if (timer) pause();
      else run();
    });
    toggle.classList.add("sf-toggle");
    const prev = button("Previous step", () => go(at - 1));
    const next = button("Next step", () => go(at + 1));
    const range = document.createElement("input");
    range.type = "range";
    range.min = "1";
    range.max = String(count);
    range.step = "1";
    range.className = "sf-range";
    range.setAttribute("aria-label", "Step");
    range.addEventListener("input", () => go(Number(range.value) - 1));
    bar.append(toggle, prev, next, range);
    figure.querySelector(".step-figure-stills").after(status, bar);
    figure.classList.add("step-live");

    let at = -1;
    let timer = 0;
    let touched = false;
    let ran = false;

    const sync = () => {
      const name = timer ? "Pause" : at === count - 1 ? "Replay" : "Play";
      if (toggle.textContent !== name) toggle.textContent = name;
      attr(toggle, "hidden", reduced.matches ? "" : null);
      attr(prev, "aria-disabled", at > 0 ? null : "true");
      attr(next, "aria-disabled", at + 1 < count ? null : "true");
    };
    // Shows still *k*. With *say* the line is spoken: a step the reader
    // takes. While the figure runs, the line changes with the status off.
    const show = (k, say) => {
      k = clampStep(k, count);
      if (k !== at) stills.forEach((s, i) => s.classList.toggle("step-on", i === k));
      at = k;
      const { head, text } = line(data, k);
      range.value = String(k + 1);
      attr(range, "aria-valuetext", `${head}${data.steps[k].title}`);
      attr(status, "aria-live", say ? "polite" : "off");
      status.textContent = head + text;
      sync();
    };
    const stop = () => {
      clearTimeout(timer);
      timer = 0;
    };
    const pause = () => {
      stop();
      sync();
    };
    const tick = () => {
      const k = following(at, count);
      if (k === null) {
        ran = true;
        pause();
        return;
      }
      show(k);
      timer = setTimeout(tick, STEP_MS);
    };
    const run = () => {
      stop();
      if (at === count - 1) show(0);
      timer = setTimeout(tick, STEP_MS);
      sync();
    };
    const go = (k) => {
      touched = true;
      stop();
      show(k, true);
    };

    // Left and right step while a button has focus; the range takes its own.
    bar.addEventListener("keydown", (e) => {
      if (e.target === range) return;
      const by = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
      if (!by || e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return;
      e.preventDefault();
      go(at + by);
    });

    show(firstStep(data, reduced.matches));

    // By itself the figure runs once, from when half of it is in the window,
    // never under reduced motion or after the reader has used a control. It
    // waits when it leaves the window or the tab is hidden.
    let half = false;
    const auto = () => {
      const away = !half || document.hidden;
      if (away) {
        if (timer) pause();
      } else if (!touched && !ran && !timer && !reduced.matches) run();
    };
    new IntersectionObserver(
      (entries) => {
        for (const e of entries) half = e.intersectionRatio >= 0.5;
        auto();
      },
      { threshold: 0.5 }
    ).observe(figure);
    document.addEventListener("visibilitychange", auto);
    if (reduced.addEventListener) {
      reduced.addEventListener("change", () => {
        if (reduced.matches) {
          stop();
          if (!touched) show(data.key);
        }
        sync();
      });
    }
  }

  function start() {
    document.querySelectorAll("figure.step-figure").forEach(mount);
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();
