import { Dashboard } from "../pages/Dashboard";
import { Experiments } from "../pages/Experiments";
import { Model } from "../pages/Model";
import { Help } from "../pages/Help";
import { About } from "../pages/About";

// Analysis state stays in App; changing pages never starts an inference.
export function ConsoleViews({ view, ...props }) {
  const Page = {
    overview: Dashboard,
    experiments: Experiments,
    model: Model,
    help: Help,
    about: About,
  }[view];
  return Page ? <Page {...props} /> : null;
}
