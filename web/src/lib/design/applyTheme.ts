// Applies a resolved theme on `<html>` (`data-theme`, `data-theme-id`, and custom inline CSS colour vars).
import type { Theme } from './themes';
import { colorVars } from './tokens';

export function applyTheme(root: HTMLElement, theme: Theme) {
  root.dataset.theme = theme.mode;
  root.dataset.themeId = theme.base;
  const keep = new Map(theme.vars);
  for (const [, name] of colorVars) if (!keep.has(name)) root.style.removeProperty(name);
  for (const [name, value] of theme.vars) if (root.style.getPropertyValue(name) !== value) root.style.setProperty(name, value);
}
