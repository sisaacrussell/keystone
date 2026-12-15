import {
  Activity,
  AudioLines,
  BookOpen,
  Camera,
  Car,
  CheckCircle2,
  Code2,
  Container,
  Cpu,
  Download,
  FileCode2,
  HardDrive,
  Home,
  Languages,
  Laptop,
  LifeBuoy,
  Network,
  ScanFace,
  Search,
  Server,
  Settings,
  Shield,
  Sparkles,
  Terminal,
  type LucideIcon,
} from 'lucide-react';
import { createElement } from 'react';

const ICONS: Record<string, LucideIcon> = {
  Activity,
  AudioLines,
  BookOpen,
  Camera,
  Car,
  CheckCircle2,
  Code2,
  Container,
  Cpu,
  Download,
  FileCode2,
  HardDrive,
  Home,
  Languages,
  Laptop,
  LifeBuoy,
  Network,
  ScanFace,
  Search,
  Server,
  Settings,
  Shield,
  Sparkles,
  Terminal,
};

/** Resolves a Lucide icon name from meta.json or frontmatter into a crisp 14px SVG element. */
export function resolveIcon(name: string | undefined) {
  if (!name) return undefined;
  const Icon = ICONS[name];
  return Icon ? createElement(Icon) : undefined;
}
