// A11y test guard verifying every `.field` message has an id referenced in its control's `aria-describedby`.
const CONTROLS = 'input:not([type="hidden"]), select, textarea, [role="radiogroup"]';

export function undescribedFields(root: ParentNode): string[] {
  const out: string[] = [];
  for (const field of root.querySelectorAll<HTMLElement>('.field')) {
    const label = field.querySelector('label')?.textContent?.trim() || '(unlabelled field)';
    const controls = [...field.querySelectorAll<HTMLElement>(CONTROLS)];
    for (const m of [...field.children].filter((el): el is HTMLParagraphElement => el.tagName === 'P')) {
      if (!m.id) { out.push(`${label}: "${m.textContent?.trim()}" has no id`); continue; }
      for (const c of controls) if (!(c.getAttribute('aria-describedby') ?? '').split(/\s+/).includes(m.id)) out.push(`${label}: its ${c.tagName.toLowerCase()} is not described by #${m.id}`);
    }
  }
  return out;
}
