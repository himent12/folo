// Fallback screen for unmatched routes (rendered directly by App, not a lazy chunk).
import Crosshair from '$icons/crosshair';
import { effect } from 'fw';
import { href, router } from '$lib/router';
import { setCrumbs } from '$lib/shell/crumbs';
import Page from '$lib/shell/Page';
import Button from '$lib/ui/Button';
import EmptyState from '$lib/ui/EmptyState';

export default function NotFound() {
  effect(() => setCrumbs({ label: 'Not found' }));
  return (
    <Page title="Not found">
      <EmptyState icon={Crosshair} title="Nothing in frame" description={`There is no page at ${router.route.path}. It may have moved, or the link is wrong.`} actions={() => <Button href={href('/')}>Go to Overview</Button>} />
    </Page>
  );
}
