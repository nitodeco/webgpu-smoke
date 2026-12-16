import solid from "@solidjs/vite-plugin";
import { defineConfig } from "vite-plus";

export default defineConfig({
  plugins: [solid()],
  worker: { format: "es" },
  build: { target: "esnext" },
  fmt: {
    printWidth: 100,
    semi: true,
    singleQuote: false,
    trailingComma: "all",
    sortPackageJson: true,
    ignorePatterns: ["dist/**", "pnpm-lock.yaml"],
  },
  lint: {
    ignorePatterns: ["dist/**"],
    options: { typeAware: true, typeCheck: true },
    plugins: ["typescript", "unicorn", "oxc", "import", "promise"],
    categories: {
      correctness: "error",
      suspicious: "error",
      pedantic: "error",
      perf: "error",
    },
    rules: {
      "eslint/prefer-const": "error",
      "eslint/no-var": "error",
      "eslint/eqeqeq": "error",
      "eslint/curly": "error",
      "eslint/no-else-return": "error",
      "eslint/no-console": ["error", { allow: ["error"] }],
      "eslint/no-restricted-syntax": [
        "error",
        { selector: "SwitchStatement", message: "Use lookup tables instead of switch." },
        { selector: "TSAsExpression:not([typeAnnotation.typeName.name='const'])", message: "Avoid type casts." },
      ],
      "typescript/consistent-type-imports": "error",
      "typescript/consistent-type-definitions": ["error", "type"],
      "typescript/no-explicit-any": "error",
      "typescript/no-non-null-assertion": "error",
      "typescript/array-type": ["error", { default: "array-simple" }],
      "unicorn/no-array-for-each": "error",
      "unicorn/prefer-at": "error",
      "unicorn/no-null": "error",
      "unicorn/filename-case": ["error", { cases: { camelCase: true, pascalCase: true } }],
      "import/no-default-export": "off",
      "eslint/max-lines-per-function": "off",
      "eslint/max-lines": "off",
      "eslint/no-magic-numbers": "off",
    },
  },
});
