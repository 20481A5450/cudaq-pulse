// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// The tutorials' step and choose figures (docs/_ext/step_figure.py): stills
// that a figure script drew from the page's own code, one shown at a time.
// This file draws nothing; it shows one still, says what it shows, and moves
// to another. A step figure runs once while it is in view, and its buttons
// pause it and step through it; a choose figure shows the still the reader
// picks. A reader who asks for reduced motion is shown the key still, the one
// that stands for the figure, and nothing moves by itself. Without this
// script the page shows the key still alone. Only the key still loads with
// the page: another is fetched just before it is shown, and stays hidden
// until it has loaded. The model functions at the top are pure;
// tests/test_step_figure.py runs them under Node.
"use strict";

(function () {
  const STEP_MS = 1600;

  // ── Model ──────────────────────────────────────────────────────────────

  function clampStep(k, count) {
    return Math.max(0, Math.min(count - 1, k));
  }

  // The still a figure shows first: a choose figure's key still; a step
  // figure's key still under reduced motion, else its first, from which it
  // runs.
  function firstStep(data, reduced) {
    return data.kind === "choose" || reduced ? data.key : 0;
  }

  // The still after *k* while the figure runs, or null at the end of the run.
  function following(k, count) {
    return k + 1 < count ? k + 1 : null;
  }

  // The stills to fetch when *k* is shown: it, and the one after it.
  function toFetch(k, count) {
    return k + 1 < count ? [k, k + 1] : [k];
  }

  // The choice a key moves to from *k*, round the group as radio buttons do,
  // or null for a key that moves nothing.
  function moved(key, k, count) {
    if (key === "ArrowRight" || key === "ArrowDown") return (k + 1) % count;
    if (key === "ArrowLeft" || key === "ArrowUp") return (k + count - 1) % count;
    if (key === "Home") return 0;
    if (key === "End") return count - 1;
    return null;
  }

  // What the line under the figure says at still *k*: where the figure is and
  // the still's description.
  function line(data, k) {
    const step = data.steps[k];
    const head =
      data.kind === "choose" ? `${data.label}: ${step.choice}. ` : `Step ${k + 1} of ${data.steps.length}: `;
    return { head, text: step.desc || step.title };
  }

  const api = { STEP_MS, clampStep, firstStep, following, toFetch, moved, line };
  if (typeof module === "object" && module.exports) module.exports = api;
  if (typeof document === "undefined") return;

  // ── Playback ───────────────────────────────────────────────────────────

  let count = 0;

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

  // The image of *still* that the page's theme shows.
  function themed(still) {
    const dark = document.documentElement.dataset.theme === "dark";
    return still.querySelector(dark ? "img.only-dark" : "img.only-light") || still.querySelector("img");
  }

  function mount(figure) {
    const data = JSON.parse(figure.querySelector("script.step-figure-data").textContent);
    const stills = Array.from(figure.querySelectorAll(".step-still"));
    const total = stills.length;
    if (total !== data.steps.length) return;
    const choose = data.kind === "choose";
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)");
    const id = `sf${count++}`;

    const status = document.createElement("p");
    status.className = "step-figure-status";
    status.setAttribute("role", "status");
    status.setAttribute("aria-live", "off");
    const bar = document.createElement("div");
    bar.className = "step-figure-controls";

    let at = -1;
    let want = -1;
    let timer = 0;
    let touched = false;
    let ran = false;

    // Starts fetching the stills *k* needs; calls *then* once still k can show.
    const fetch = (k, then) => {
      for (const j of toFetch(k, total)) {
        const img = themed(stills[j]);
        if (img) img.loading = "eager";
      }
      const img = themed(stills[k]);
      if (!then) return;
      if (!img || (img.complete && img.naturalWidth > 0)) then();
      else {
        img.addEventListener("load", then, { once: true });
        img.addEventListener("error", then, { once: true });
      }
    };

    let sync = () => {};
    // Shows still *k* once it has loaded. With *say* the line is spoken: a
    // step or a choice the reader makes. While a figure runs, the line changes
    // with the status off.
    const show = (k, say) => {
      k = clampStep(k, total);
      want = k;
      fetch(k, () => {
        if (want !== k) return;
        if (k !== at) stills.forEach((s, i) => s.classList.toggle("step-on", i === k));
        at = k;
        const { head, text } = line(data, k);
        attr(status, "aria-live", say ? "polite" : "off");
        status.textContent = head + text;
        sync();
      });
    };

    if (choose) {
      const name = document.createElement("span");
      name.className = "sf-label";
      name.id = `${id}-label`;
      name.textContent = data.label;
      const group = document.createElement("div");
      group.className = "sf-choices";
      group.setAttribute("role", "radiogroup");
      group.setAttribute("aria-labelledby", name.id);
      const radios = data.steps.map((step, k) => {
        const b = button(step.choice, () => show(k, true));
        b.setAttribute("role", "radio");
        // Fetch a still the reader points at, so it is there when picked.
        b.addEventListener("pointerenter", () => fetch(k));
        b.addEventListener("focus", () => fetch(k));
        return b;
      });
      group.append(...radios);
      group.addEventListener("keydown", (e) => {
        const k = moved(e.key, want, total);
        if (k === null || e.altKey || e.ctrlKey || e.metaKey) return;
        e.preventDefault();
        show(k, true);
        radios[k].focus();
      });
      bar.append(name, group);
      sync = () => {
        radios.forEach((b, k) => {
          attr(b, "aria-checked", k === at ? "true" : "false");
          b.tabIndex = k === at ? 0 : -1;
        });
      };
      stills[total - 1].after(status, bar);
      figure.classList.add("step-live");
      at = data.key;
      stills.forEach((s, i) => s.classList.toggle("step-on", i === at));
      status.textContent = Object.values(line(data, at)).join("");
      sync();
      return;
    }

    const toggle = button("Play", () => {
      touched = true;
      if (timer) pause();
      else run();
    });
    toggle.classList.add("sf-toggle");
    const prev = button("Previous step", () => go(want - 1));
    const next = button("Next step", () => go(want + 1));
    const range = document.createElement("input");
    range.type = "range";
    range.min = "1";
    range.max = String(total);
    range.step = "1";
    range.className = "sf-range";
    range.setAttribute("aria-label", "Step");
    range.addEventListener("input", () => go(Number(range.value) - 1));
    bar.append(toggle, prev, next, range);
    stills[total - 1].after(status, bar);
    figure.classList.add("step-live");

    sync = () => {
      const label = timer ? "Pause" : at === total - 1 ? "Replay" : "Play";
      if (toggle.textContent !== label) toggle.textContent = label;
      attr(toggle, "hidden", reduced.matches ? "" : null);
      attr(prev, "aria-disabled", at > 0 ? null : "true");
      attr(next, "aria-disabled", at + 1 < total ? null : "true");
      range.value = String(at + 1);
      attr(range, "aria-valuetext", `Step ${at + 1} of ${total}: ${data.steps[at].title}`);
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
      const k = following(want, total);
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
      if (want === total - 1) show(0);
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
      go(want + by);
    });

    // The key still is on show until the figure comes near the window and its
    // first still has loaded, so a reader who never scrolls to it fetches no
    // other still.
    at = want = data.key;
    stills.forEach((s, i) => s.classList.toggle("step-on", i === at));
    status.textContent = Object.values(line(data, at)).join("");
    sync();

    // By itself the figure runs once, from when half of it is in the window,
    // never under reduced motion or after the reader has used a control. It
    // waits when it leaves the window or the tab is hidden.
    let near = false;
    let half = false;
    const auto = () => {
      const away = !half || document.hidden;
      if (away) {
        if (timer) pause();
      } else if (!touched && !ran && !timer && !reduced.matches) run();
    };
    new IntersectionObserver(
      (entries) => {
        for (const e of entries) {
          half = e.intersectionRatio >= 0.5;
          if (e.isIntersecting && !near && !touched) {
            near = true;
            show(firstStep(data, reduced.matches));
          }
        }
        auto();
      },
      { threshold: [0, 0.5] }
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
