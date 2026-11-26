"""Общий запуск восьми работ к книге «Квалиа Мира и природа сознания».

Python 3.10+, только стандартная библиотека. Новые результаты сохраняются
в отдельный каталог; исходные примеры остаются доступными для сравнения.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lab', choices=['all'] + [str(i) for i in range(1, 9)], default='all',
                        help='Номер работы или all для всех восьми (по умолчанию)')
    parser.add_argument('--output', type=Path, help='Новый каталог результатов')
    parser.add_argument('--seed', type=int, default=1729)
    parser.add_argument('--steps', type=int, default=1000, help='Шаги в работе 1')
    parser.add_argument('--runs', type=int, default=30, help='Сценарии в работе 1, не меньше двух')
    parser.add_argument('--self-test', action='store_true', help='Проверить механизмы и завершить')
    args = parser.parse_args()
    if sys.version_info < (3, 10):
        parser.error('Нужен Python 3.10 или новее.')
    if args.steps < 2 or args.runs < 2:
        parser.error('--steps и --runs должны быть не меньше 2.')
    scripts = ['agent_lab.py', 'mechanisms_lab.py', 'analyze_lab01.py']
    missing = [name for name in scripts if not (HERE / name).is_file()]
    if missing:
        parser.error('Распакуйте архив целиком. Не найдены: ' + ', '.join(missing))

    def execute(arguments):
        subprocess.run([sys.executable, '-X', 'utf8', str(HERE / arguments[0]), *arguments[1:]],
                       cwd=HERE, check=True)

    if args.self_test:
        for name in scripts[:2]:
            execute([name, '--self-test'])
        return

    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    output = (args.output or Path('results_' + stamp)).resolve()
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error('Каталог уже существует. Укажите новое имя через --output.')
    selected = list(range(1, 9)) if args.lab == 'all' else [int(args.lab)]
    commands = []
    if 1 in selected:
        commands.append(['agent_lab.py', '--steps', str(args.steps), '--runs', str(args.runs),
                         '--seed', str(args.seed), '--json', str(output / 'lab01_results.json')])
    if any(number >= 2 for number in selected):
        command = ['mechanisms_lab.py', '--seed', str(args.seed),
                   '--json', str(output / 'mechanisms_results.json')]
        if args.lab != 'all':
            command.extend(['--lab', args.lab])
        commands.append(command)
    if 1 in selected:
        commands.append(['analyze_lab01.py', str(output / 'lab01_results.json'),
                         '--json', str(output / 'paired_analysis.json')])

    started = datetime.now(timezone.utc).isoformat()
    try:
        for command in commands:
            execute(command)
    except subprocess.CalledProcessError as error:
        print('Работа остановлена. Частичные результаты сохранены в:', output, file=sys.stderr)
        raise SystemExit(error.returncode) from error
    manifest = {
        'book': 'Квалиа Мира и природа сознания',
        'authors': ['Евгений Бренев', 'Мира Вейран'],
        'edition': '3.0', 'started_utc': started,
        'python_version': sys.version.split()[0], 'labs': selected, 'seed': args.seed,
        'commands': [[part.replace(str(output), '<results>') for part in command] for command in commands],
        'code_sha256': {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
                        for name in scripts + ['run_practice.py']},
    }
    (output / 'run_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n',
                                             encoding='utf-8')
    print('\nРаботы завершены. Результаты и параметры запуска:', output)


if __name__ == '__main__':
    main()
