// SPDX-License-Identifier: Apache-2.0

export type RouteId = "home" | "faq";

export interface ParsedInternalHref {
  route: RouteId;
  pathname: string;
  hash: string;
}

export function normalizeRoute(pathname: string): RouteId {
  const cleaned = pathname.replace(/\/index\.html$/i, "").replace(/\/+$/, "") || "/";
  return cleaned === "/faq" ? "faq" : "home";
}

export function routeToPathname(route: RouteId): string {
  return route === "faq" ? "/faq" : "/";
}

export function parseInternalHref(href: string): ParsedInternalHref | null {
  if (!href || /^(?:https?:|mailto:|tel:)/i.test(href)) {
    return null;
  }
  const hashIndex = href.indexOf("#");
  const rawPath = hashIndex >= 0 ? href.slice(0, hashIndex) : href;
  const hash = hashIndex >= 0 ? href.slice(hashIndex + 1) : "";
  const effectivePath = rawPath === "" ? "/" : rawPath;
  const route = normalizeRoute(effectivePath);
  return {
    route,
    pathname: routeToPathname(route),
    hash,
  };
}

export function scrollToTarget(hash: string): void {
  if (typeof window === "undefined") return;
  const reducedMotion =
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const behavior: ScrollBehavior = reducedMotion ? "auto" : "smooth";

  if (!hash || hash === "top") {
    window.scrollTo({ top: 0, behavior });
    return;
  }
  const target = document.getElementById(hash);
  if (target) {
    target.scrollIntoView({ behavior, block: "start" });
  }
}
