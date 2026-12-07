import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
// base "./" so the built app also works when opened from a static file server
export default defineConfig({
    plugins: [react()],
    base: "./",
    server: { port: 5173, open: true },
});
