const backendUrl = process.env.RENDER_BACKEND_URL?.trim();

if (!backendUrl) {
  throw new Error(
    "Missing RENDER_BACKEND_URL. Set it in Vercel to the public HTTPS URL of the Render service."
  );
}

let backendOrigin;
try {
  const parsed = new URL(backendUrl);
  if (parsed.protocol !== "https:" || parsed.pathname !== "/" || parsed.search || parsed.hash) {
    throw new Error("Expected an HTTPS origin without a path, query, or fragment.");
  }
  backendOrigin = parsed.origin;
} catch (error) {
  throw new Error(`Invalid RENDER_BACKEND_URL: ${error.message}`);
}

export const config = {
  framework: null,
  outputDirectory: "webapp/static",
  rewrites: [
    { source: "/api/:path*", destination: `${backendOrigin}/api/:path*` },
    { source: "/files/:path*", destination: `${backendOrigin}/files/:path*` },
    { source: "/static/:path*", destination: "/:path*" },
  ],
};
