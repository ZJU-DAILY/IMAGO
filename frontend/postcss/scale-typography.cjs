/** Enlarge typography only; inherited ratios and layout dimensions are unchanged. */
module.exports = (options = {}) => {
  const factor = options.factor ?? 1.5;
  if (!Number.isFinite(factor) || factor <= 0) throw new Error("Invalid typography scale");
  // em/%/unitless values already follow their inherited font size. rem uses the
  // unchanged document root, so it must be scaled explicitly alongside px/vw/vh.
  const absoluteLength = /(?<![\w.-])(-?(?:\d*\.)?\d+)(px|rem|(?:s|l|d)?v[wh]|vmin|vmax)\b/g;
  return {
    postcssPlugin: "mira-scale-typography",
    OnceExit(root) {
      root.walkDecls(/^(?:font-size|line-height)$/, (declaration) => {
        declaration.value = declaration.value.replace(absoluteLength, (_, number, unit) =>
          `${Number((Number(number) * factor).toFixed(6))}${unit}`);
      });
    },
  };
};
module.exports.postcss = true;
