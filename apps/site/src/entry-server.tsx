// SPDX-License-Identifier: Apache-2.0
import { StrictMode } from "react";
import { renderToString } from "react-dom/server";
import { App } from "./App";
import { buildFaqJsonLd, FAQ_ITEMS, FAQ_PAGE_META } from "./data/faqContent";

export function render(pathname = "/"): string {
  return renderToString(
    <StrictMode>
      <App initialPath={pathname} />
    </StrictMode>
  );
}

export function getFaqHeadMetadata() {
  return {
    title: FAQ_PAGE_META.title,
    description: FAQ_PAGE_META.description,
    ogDescription: FAQ_PAGE_META.ogDescription,
    canonicalUrl: FAQ_PAGE_META.canonicalUrl,
    questionCount: FAQ_ITEMS.length,
    jsonLd: buildFaqJsonLd(),
  };
}
