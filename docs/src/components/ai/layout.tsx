'use client';
import { DocsLayout as Layout, type DocsLayoutProps } from 'fumadocs-ui/layouts/docs';
import { SidebarBanner, SidebarSupportCard } from '@/components/branding';
import { AIChat, AIChatMobileTrigger, AIChatPanel, AIChatTrigger, useAIChat } from './search';

export function DocsLayout(props: DocsLayoutProps) {
  return (
    <AIChat>
      <ChatLayout {...props} />
      <AIChatTrigger />
    </AIChat>
  );
}

function ChatLayout(props: DocsLayoutProps) {
  const { open, setOpen } = useAIChat();

  return (
    <Layout
      {...props}
      nav={{
        ...props.nav,
        children: (
          <>
            {props.nav?.children}
            <AIChatMobileTrigger />
          </>
        ),
      }}
      sidebar={{
        ...props.sidebar,
        banner: <SidebarBanner />,
        footer: <SidebarSupportCard />,
      }}
      aiChat={{ open, onOpenChange: setOpen, panel: <AIChatPanel /> }}
    />
  );
}
