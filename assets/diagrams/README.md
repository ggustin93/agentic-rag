# Diagrams

`architecture-stack.png` is rendered from `architecture-stack.mmd` with the mermaid-cli declared in
the root `package.json`:

```bash
npm ci && npx mmdc -i assets/diagrams/architecture-stack.mmd -o assets/diagrams/architecture-stack.png -w 2400 -b white
```

The README embeds the same diagram as a Mermaid block.
