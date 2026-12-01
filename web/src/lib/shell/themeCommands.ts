// Command palette "Theme: <name>" commands for built-in and custom themes across dark and light modes.
import SunMoon from '$icons/sun-moon';
import { prefs } from '$lib/prefs';

/** Returns scoped command palette entries for every dark and light theme. */
export function themeCommands() {
  const active = prefs.activeTheme.id;
  return (['dark', 'light'] as const).flatMap((mode) =>
    prefs.themesFor(mode).map((t) => ({
      id: `theme-${t.id}`,
      group: 'Actions',
      label: `Theme: ${t.name}`,
      match: [t.name, `${t.name} theme`, `${mode} theme`],
      hint: [mode === 'dark' ? 'Dark' : 'Light', ...(t.custom ? ['custom'] : []), ...(t.id === active ? ['in use'] : [])],
      scoped: true,
      icon: SunMoon,
      run: () => void prefs.useTheme(t.id),
    })),
  );
}
