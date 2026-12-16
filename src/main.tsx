import { render } from "@solidjs/web";

import { App } from "./App";

const maybeRoot = document.querySelector("#root");

if (maybeRoot) {
  render(() => <App />, maybeRoot);
}
