'use client';
import type { ReactNode } from 'react';
import { useChat } from '@ai-sdk/react';
import { DefaultChatTransport, type InferUITool, type Tool, type UIMessage } from 'ai';
import { type AIChatClientData, AIChatProvider, AIChatSearch } from './chat';
import { DOCS_PATH } from '@/lib/shared';

export { AIChatMobileTrigger, AIChatPanel, AIChatTrigger, useAIChat } from './chat';

export type SearchTool = Tool<
  { query: string; limit: number },
  { doc?: { url: string; title: string } | null }[]
>;

export type ChatUIMessage = UIMessage<
  never,
  { client: AIChatClientData },
  { search: InferUITool<SearchTool> }
>;

export function AIChat({ children }: { children: ReactNode }) {
  const chat = useChat<ChatUIMessage>({
    id: 'search',
    throttle: 40,
    transport: new DefaultChatTransport({
      // Answered by the Worker (worker/chat.ts) from the docs indexed in Cloudflare AI Search.
      api: `${DOCS_PATH}/api/chat`,
    }),
  });

  return (
    <AIChatProvider
      chat={chat}
      renderPart={renderPart}
      description="Answers come from these docs. AI can make mistakes, so check the linked pages."
      suggestions={[
        'Summarize this page',
        'Which install method should I use?',
        'Why is Find Anything returning nothing?',
      ]}
    >
      {children}
    </AIChatProvider>
  );
}

function renderPart(part: ChatUIMessage['parts'][number], live: boolean) {
  if (part.type === 'tool-search') return <AIChatSearch part={part} live={live} />;
}
