import { useMemo } from 'react';
import { useTheme } from '../contexts/ThemeContext';

export interface ChartThemePalette {
  grid: string;
  axis: string;
  legendText: string;
  tooltipBg: string;
  tooltipBorder: string;
  tooltipText: string;
  cursorFill: string;
  series1: string;
  series2: string;
  series3: string;
  series4: string;
  tooltipStyle: {
    backgroundColor: string;
    borderColor: string;
    color: string;
    borderRadius: string;
    fontSize: string;
    boxShadow: string;
  };
  tooltipLabelStyle: {
    color: string;
    fontWeight: number;
    marginBottom: string;
  };
  tooltipItemStyle: {
    color: string;
  };
}

export function useChartTheme(): ChartThemePalette {
  const { theme } = useTheme();
  return useMemo(() => {
    const isDark = theme === 'dark';
    const tooltipBg = isDark ? '#162113' : '#FFFFFF';
    const tooltipBorder = isDark ? '#3D5034' : '#BDCAB4';
    const tooltipText = isDark ? '#F3F6F0' : '#111A0E';
    const axis = isDark ? '#A9B6A2' : '#3F4D3A';
    return {
      grid: isDark ? '#273721' : '#D7DFCF',
      axis,
      legendText: axis,
      tooltipBg,
      tooltipBorder,
      tooltipText,
      cursorFill: isDark ? 'rgba(163, 217, 119, 0.08)' : 'rgba(59, 100, 21, 0.06)',
      series1: isDark ? '#A3D977' : '#3B6415',
      series2: isDark ? '#61922B' : '#61922B',
      series3: isDark ? '#DAB753' : '#9B7A1E',
      series4: isDark ? '#6F8267' : '#72806C',
      tooltipStyle: {
        backgroundColor: tooltipBg,
        borderColor: tooltipBorder,
        color: tooltipText,
        borderRadius: '0.625rem',
        fontSize: '12px',
        boxShadow: isDark
          ? '0 12px 32px -12px rgba(0, 0, 0, 0.85)'
          : '0 10px 26px -12px rgba(17, 26, 14, 0.2)',
      },
      tooltipLabelStyle: {
        color: tooltipText,
        fontWeight: 600,
        marginBottom: '4px',
      },
      tooltipItemStyle: {
        color: tooltipText,
      },
    };
  }, [theme]);
}
