'use client';

import { useState } from 'react';
import { BookOpen } from 'lucide-react';
import { Button } from '@/components/ui/button';
import {
  Sheet,
  SheetContent,
  SheetHeader,
  SheetTitle,
  SheetDescription,
  SheetTrigger,
} from '@/components/ui/sheet';
import { useSystemInfo } from '@/hooks/useSystemInfo';
import { InfoSheetContent } from './InfoSheetContent';

export function InfoSheet() {
  const [open, setOpen] = useState(false);
  const { config, documents, webSources, loading } = useSystemInfo(open);

  return (
    <Sheet open={open} onOpenChange={setOpen}>
      <SheetTrigger asChild>
        <Button variant="ghost" size="sm">
          <BookOpen className="h-4 w-4 mr-2" />
          Knowledge
        </Button>
      </SheetTrigger>
      <SheetContent
        side="right"
        className="w-full sm:w-[540px] lg:w-[640px] sm:max-w-none overflow-y-auto"
      >
        <SheetHeader>
          <SheetTitle>Ingested Sources</SheetTitle>
          <SheetDescription>
            Documents and websites indexed in the knowledge base
          </SheetDescription>
        </SheetHeader>
        <div className="px-4 pb-6">
          <InfoSheetContent
            config={config}
            documents={documents}
            webSources={webSources}
            loading={loading}
          />
        </div>
      </SheetContent>
    </Sheet>
  );
}
