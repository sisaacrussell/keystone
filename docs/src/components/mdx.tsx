import defaultMdxComponents from 'fumadocs-ui/mdx';
import { Accordion, Accordions } from 'fumadocs-ui/components/accordion';
import { Card as BaseCard, Cards } from 'fumadocs-ui/components/card';
import { Step, Steps } from 'fumadocs-ui/components/steps';
import { Tab, Tabs, type TabProps } from 'fumadocs-ui/components/tabs';
import type { ComponentProps } from 'react';
import type { MDXComponents } from 'mdx/types';
import { CameraFlowDiagram, NetworkDiagram, VisionPipelineDiagram } from '@/components/diagrams';
import { DocImage, ThemeImage } from '@/components/theme-image';
import { resolveIcon } from '@/lib/icons';

type CardProps = Omit<ComponentProps<typeof BaseCard>, 'icon'> & {
  icon?: ComponentProps<typeof BaseCard>['icon'] | string;
};

/** Card wrapper that lets MDX pass a Lucide icon name string, e.g. `<Card icon="Container" ... />`. */
function Card({ icon, ...props }: CardProps) {
  return <BaseCard {...props} icon={typeof icon === 'string' ? resolveIcon(icon) : icon} />;
}

/** Components every page can use without importing them. */
export function getMDXComponents(components?: MDXComponents) {
  return {
    ...defaultMdxComponents,
    Accordion,
    Accordions,
    Card,
    Cards,
    CameraFlowDiagram,
    DocImage,
    NetworkDiagram,
    Step,
    Steps,
    Tab: (props: TabProps) => <Tab {...props} keepMounted />,
    Tabs,
    ThemeImage,
    VisionPipelineDiagram,
    ...components,
  } satisfies MDXComponents;
}

export const useMDXComponents = getMDXComponents;

declare global {
  type MDXProvidedComponents = ReturnType<typeof getMDXComponents>;
}
