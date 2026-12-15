import type { Metadata, Viewport } from 'next';
import Script from 'next/script';
import { GeistMono } from 'geist/font/mono';
import { GeistSans } from 'geist/font/sans';
import { Provider } from '@/components/provider';
import { AUTHOR, DOCS_PATH, SITE, description } from '@/lib/shared';
import './global.css';

export const metadata: Metadata = {
  metadataBase: new URL(SITE),
  title: { default: 'Keystone Docs', template: '%s · Keystone Docs' },
  description,
  applicationName: 'Keystone',
  authors: [{ name: AUTHOR.name, url: AUTHOR.url }],
  creator: AUTHOR.name,
  icons: {
    icon: { url: `${DOCS_PATH}/icon.svg`, type: 'image/svg+xml' },
    apple: `${DOCS_PATH}/apple-touch-icon.png`,
  },
  twitter: { card: 'summary_large_image' },
};

export const viewport: Viewport = {
  colorScheme: 'light dark',
  themeColor: [
    { media: '(prefers-color-scheme: light)', color: '#fafafa' },
    { media: '(prefers-color-scheme: dark)', color: '#0a0a0a' },
  ],
};

export default function Layout({ children }: LayoutProps<'/'>) {
  return (
    <html lang="en" className={`${GeistSans.variable} ${GeistMono.variable} font-sans`} suppressHydrationWarning>
      <body className="flex min-h-screen flex-col">
        <Provider>{children}</Provider>
        {process.env.NODE_ENV === 'production' && (
          <>
            <Script id="gtm-init">{`
              window.dataLayer = window.dataLayer || [];
              window.dataLayer.push({ 'gtm.start': Date.now(), event: 'gtm.js' });
            `}</Script>
            <Script src="https://www.googletagmanager.com/gtm.js?id=GTM-TPNC3FLP" fetchPriority="low" />
          </>
        )}
      </body>
    </html>
  );
}
