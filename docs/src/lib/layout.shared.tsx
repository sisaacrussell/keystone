import type { BaseLayoutProps } from 'fumadocs-ui/layouts/shared';
import { DOCS_PATH, repoUrl } from './shared';

/** Keystone's mark: an archway of three stones, the keystone in blue. Same artwork as keystone.armstr.ng. */
function Mark() {
  return (
    <svg width="22" height="22" viewBox="0 0 24 24" aria-hidden="true" className="shrink-0">
      <rect width="24" height="24" rx="6" className="fill-[#171717] dark:fill-[#ededed]" />
      <g transform="translate(0 0.2)">
        <path
          className="fill-[#fafafa] dark:fill-[#0a0a0a]"
          d="M4 18.6L4 15.2A8 8 0 0 1 8.37 8.07L10.18 11.64A4 4 0 0 0 8 15.2L8 18.6Z"
        />
        <path
          className="fill-[#3d8fff] dark:fill-[#006bff]"
          d="M9.53 7.59A8 8 0 0 1 14.47 7.59L13.24 11.4A4 4 0 0 0 10.76 11.4Z"
        />
        <path
          className="fill-[#fafafa] dark:fill-[#0a0a0a]"
          d="M15.63 8.07A8 8 0 0 1 20 15.2L20 18.6L16 18.6L16 15.2A4 4 0 0 0 13.82 11.64Z"
        />
      </g>
    </svg>
  );
}

export function baseOptions(): BaseLayoutProps {
  return {
    nav: {
      title: (
        <>
          <Mark />
          <span className="font-semibold tracking-tight">Keystone</span>
          <span className="text-fd-muted-foreground">Docs</span>
        </>
      ),
      url: `${DOCS_PATH}/`,
    },
    githubUrl: repoUrl,
  };
}
