import type { ReactNode } from 'react';
import { cn } from '@/lib/cn';

interface BaseImageProps {
  alt: string;
  width: number;
  height: number;
  caption?: string;
  /** Set true only on the single above-the-fold LCP image. */
  priority?: boolean;
  className?: string;
}

export interface DocImageProps extends BaseImageProps {
  src: string;
}

export interface ThemeImageProps extends BaseImageProps {
  light: string;
  dark: string;
}

function ImageFrame({
  caption,
  className,
  children,
}: {
  caption?: string;
  className?: string;
  children: ReactNode;
}) {
  return (
    <figure className={cn('not-prose my-6', className)}>
      <div className="overflow-hidden rounded-xl border border-fd-border bg-fd-card shadow-xs">
        {children}
      </div>
      {caption && (
        <figcaption className="mt-2.5 text-center text-xs text-fd-muted-foreground">{caption}</figcaption>
      )}
    </figure>
  );
}

function imgProps(alt: string, width: number, height: number, priority: boolean) {
  return {
    alt,
    width,
    height,
    decoding: 'async' as const,
    loading: priority ? undefined : ('lazy' as const),
    fetchPriority: priority ? ('high' as const) : undefined,
  };
}

/** Framed single-theme screenshot with explicit dimensions and LCP-aware loading. */
export function DocImage({ src, alt, width, height, caption, priority = false, className }: DocImageProps) {
  return (
    <ImageFrame caption={caption} className={className}>
      <img src={src} {...imgProps(alt, width, height, priority)} className="block h-auto w-full" />
    </ImageFrame>
  );
}

/** Theme-aware screenshot that renders the light or dark WebP matching the active theme. */
export function ThemeImage({
  light,
  dark,
  alt,
  width,
  height,
  caption,
  priority = false,
  className,
}: ThemeImageProps) {
  const shared = imgProps(alt, width, height, priority);
  return (
    <ImageFrame caption={caption} className={className}>
      <img src={light} {...shared} className="block h-auto w-full dark:hidden" />
      <img src={dark} {...shared} className="hidden h-auto w-full dark:block" />
    </ImageFrame>
  );
}
