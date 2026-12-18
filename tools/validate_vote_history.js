#!/usr/bin/env node
"use strict";
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const html = fs.readFileSync(process.env.VOTE_HISTORY_HTML, "utf8");
const registry = Object.create(null);
const choices = [];
const documentListeners = Object.create(null);

class Element {
  constructor(tag) {
    this.tagName = tag;
    this.children = [];
    this.dataset = {};
    this.attributes = {};
    this.listeners = Object.create(null);
    this.textContent = "";
    this.disabled = false;
    this.id = "";
    this.className = "";
    const classes = new Set();
    this.classList = {
      add: (...names) => names.forEach(n => classes.add(n)),
      remove: (...names) => names.forEach(n => classes.delete(n)),
      contains: name => classes.has(name)
    };
  }
  appendChild(child) {
    this.children.push(child);
    if (child.id) registry[child.id] = child;
    return child;
  }
  setAttribute(name, value) {
    this.attributes[name] = String(value);
    if (name === "id") { this.id = String(value); registry[this.id] = this; }
  }
  getAttribute(name) { return this.attributes[name]; }
  addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); }
  fire(type, event = {}) { (this.listeners[type] || []).forEach(fn => fn(event)); }
  click() { if (!this.disabled) this.fire("click"); }
}

function staticElement(tag, attrs) {
  const el = new Element(tag);
  Object.entries(attrs).forEach(([key, value]) => {
    if (key === "class") el.className = value;
    else if (key.startsWith("data-")) {
      const name = key.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase());
      el.dataset[name] = value;
      el.attributes[key] = value;
    } else el.setAttribute(key, value);
  });
  return el;
}

for (const match of html.matchAll(/<([a-z]+)([^>]*)\bid="([^"]+)"[^>]*>/g)) {
  const attrs = Object.fromEntries([...match[2].matchAll(/([:\w-]+)="([^"]*)"/g)].map(m => [m[1], m[2]]));
  attrs.id = match[3];
  staticElement(match[1], attrs);
}
for (const match of html.matchAll(/<button class="choice" data-treatment="([^"]+)" aria-pressed="[^"]+">/g)) {
  choices.push(staticElement("button", {class: "choice", "data-treatment": match[1], "aria-pressed": "false"}));
}
const root = staticElement("html", {});
const document = {
  documentElement: root,
  createElement: tag => new Element(tag),
  getElementById: id => {
    if (!registry[id]) throw new Error(`missing element ${id}`);
    return registry[id];
  },
  querySelectorAll: selector => selector === "[data-treatment]" ? choices : [],
  addEventListener: (type, fn) => { (documentListeners[type] ||= []).push(fn); }
};
const windowObject = {matchMedia: () => ({matches: false})};
const inline = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]).join("\n");
vm.runInNewContext(inline, {document, window: windowObject, console});

const byId = id => document.getElementById(id);
const next = byId("next"), prev = byId("prev");
const step = n => assert.strictEqual(byId("stepCount").textContent, `Step ${n} of 4`);
const treatmentCount = cls => byId("treatRows").children.filter(el => el.classList.contains(cls)).length;

assert.strictEqual(byId("baseRows").children.length, 16);
assert.strictEqual(byId("walkRows").children.length, 16);
assert.strictEqual(byId("treatRows").children.length, 16);
assert.strictEqual(byId("dots").children.length, 4);
step(1);
assert.strictEqual(byId("tally").textContent, "11 / 16");
assert.strictEqual(prev.disabled, true);
next.click(); step(2);
assert(byId("walkRows").children.every(el => el.children[3].textContent === 1 || el.children[3].textContent === "1"));
next.click(); step(3);
assert.strictEqual(byId("tally").textContent, "6 / 16");
next.click(); step(4);
assert.strictEqual(byId("walkRows").children.filter(el => el.classList.contains("flip")).length, 1);
assert.strictEqual(byId("walkRows").children[0].children[3].textContent, "0→1");
assert.strictEqual(next.disabled, true);
prev.click(); step(3);
documentListeners.keydown.forEach(fn => fn({key: "ArrowRight", preventDefault() {}}));
step(4);
documentListeners.keydown.forEach(fn => fn({key: "ArrowLeft", preventDefault() {}}));
step(3);
byId("dots").children[0].click(); step(1);

assert.strictEqual(treatmentCount("history"), 16);
assert.strictEqual(treatmentCount("restored"), 0);
choices.find(el => el.dataset.treatment === "compact").click();
assert.strictEqual(treatmentCount("restored"), 5);
assert(byId("treatRows").children.filter(el => el.classList.contains("restored")).every(el => el.dataset.kind === "z"));
choices.find(el => el.dataset.treatment === "ten").click();
assert.strictEqual(treatmentCount("restored"), 10);
assert(byId("treatRows").children.filter(el => el.classList.contains("restored")).every(el => el.dataset.kind === "z" || el.dataset.kind === "w"));
assert(byId("treatCaption").textContent.includes("32/32"));
choices.find(el => el.dataset.treatment === "none").click();
assert.strictEqual(treatmentCount("history"), 16);
byId("themeBtn").click();
assert.strictEqual(root.getAttribute("data-theme"), "dark");
assert.strictEqual(byId("themeBtn").getAttribute("aria-pressed"), "true");
byId("themeBtn").click();
assert.strictEqual(root.getAttribute("data-theme"), "light");
console.log("vote-history interactive: PASS walk=4 states dots=4 keyboard=PASS treatments=0/5/10 theme=PASS");
