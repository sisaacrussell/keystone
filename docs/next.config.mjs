import { createMDX } from 'fumadocs-mdx/next';

const withMDX = createMDX();

/** @type {import('next').NextConfig} */
const config = {
  // Plain files in out/, served by the Worker in worker/ at keystone.armstr.ng/docs.
  output: 'export',
  trailingSlash: true,
  reactStrictMode: true,
  images: { unoptimized: true },
  // Every page lives under app/docs/, so it is already at /docs. The Worker only answers /docs*,
  // so the bundles must load from there too: scripts/postbuild.mjs moves out/_next to out/docs/_next.
  assetPrefix: process.env.NODE_ENV === 'production' ? '/docs' : undefined,
};

export default withMDX(config);
