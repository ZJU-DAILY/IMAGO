import path from "node:path";

const config = {
  plugins: {
    tailwindcss: {},
    autoprefixer: {},
    [path.resolve(process.cwd(), "postcss/scale-typography.cjs")]: { factor: 1.5 },
  },
};

export default config;
