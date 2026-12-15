import { source } from '@/lib/source';
import { createFromSource } from 'fumadocs-core/search/server';

export const revalidate = false;

// The search index, exported as a static file that the Cmd+K dialog loads.
export const { staticGET: GET } = createFromSource(source, { language: 'english' });
