import { createContext, useContext } from 'react';

export type MethodologyTab = 'platform' | 'air' | 'forest' | 'plant';

interface WorkspaceContextValue {
  openMethodology: (tab?: MethodologyTab) => void;
}

export const WorkspaceContext = createContext<WorkspaceContextValue>({
  openMethodology: () => {},
});

export function useWorkspace(): WorkspaceContextValue {
  return useContext(WorkspaceContext);
}
