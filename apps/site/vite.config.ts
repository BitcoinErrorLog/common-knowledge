// SPDX-License-Identifier: Apache-2.0
import fs from "node:fs";
import path from "node:path";
import { defineConfig, type Plugin } from "vite";

function prerenderedCleanUrlsPlugin(): Plugin {
  return {
    name: "ck-prerendered-clean-urls",
    configurePreviewServer(server) {
      const distDir = path.resolve(server.config.root, server.config.build.outDir);
      server.middlewares.use((req, _res, next) => {
        const rawUrl = req.url ?? "/";
        const [pathname, query = ""] = rawUrl.split("?");
        const normalized = pathname.replace(/\/+$/, "");
        if (normalized && normalized !== "/" && !path.extname(normalized)) {
          const candidate = path.join(distDir, normalized.slice(1), "index.html");
          if (fs.existsSync(candidate)) {
            req.url = `${normalized}/index.html${query ? `?${query}` : ""}`;
          }
        }
        next();
      });
    },
  };
}

export default defineConfig({
  plugins: [prerenderedCleanUrlsPlugin()],
  esbuild: {
    jsx: "automatic",
  },
  build: {
    outDir: "dist",
    sourcemap: false,
    target: "es2022",
  },
  server: {
    host: "127.0.0.1",
    port: 4173,
  },
  preview: {
    host: "127.0.0.1",
    port: 4173,
    strictPort: true,
  },
});
