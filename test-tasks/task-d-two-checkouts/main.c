#include <stdio.h>
#include <stdlib.h>

int main(void) {
    int n;
    if (scanf("%d", &n) != 1) {
        return 0;
    }

    /* первая очередь хранится прямо а вторая в обратном порядке */
    /* служебный узел 0 соединяет начало и конец списка */
    int *prev = (int *)calloc((size_t)n + 1, sizeof(*prev));
    int *next = (int *)calloc((size_t)n + 1, sizeof(*next));
    char *answer = (char *)malloc((size_t)n + 1);

    if (prev == NULL || next == NULL || answer == NULL) {
        free(prev);
        free(next);
        free(answer);
        return 1;
    }

    int customer_num = 0;
    int total = 0;
    int size_1 = 0;
    int border = 0;
    int middle = 0;
    int answer_size = 0;

    for (int step = 0; step < n; step++) {
        int symbol;
        do {
            symbol = getchar();
        } while (symbol == ' ' || symbol == '\n' ||
                 symbol == '\r' || symbol == '\t');

        if (symbol == EOF) {
            break;
        }

        int middle_position;

        if (symbol == 'a' || symbol == 'b') {
            int node = ++customer_num;

            /* вставляем посетителя между очередями */
            int right = next[border];
            prev[node] = border;
            next[node] = right;
            next[border] = node;
            prev[right] = node;

            middle_position = total / 2;
            if (size_1 < middle_position) {
                middle_position++;
            }

            total++;
            if (symbol == 'a') {
                size_1++;
                border = node;
            }
        } else if (symbol == 'A' || symbol == 'B') {
            /* первая касса обслуживает слева а вторая справа */
            int node = symbol == 'A' ? next[0] : prev[0];
            answer[answer_size++] = (char)('0' + node % 10);

            middle_position = total / 2;
            if (node == middle) {
                middle = prev[node];
                middle_position--;
            } else if (symbol == 'A') {
                middle_position--;
            }

            /* удаляем посетителя соединяя его соседей */
            int left = prev[node];
            int right = next[node];
            next[left] = right;
            prev[right] = left;

            total--;
            if (symbol == 'A') {
                size_1--;
                if (size_1 == 0) {
                    border = 0;
                }
            }
        } else if (symbol == '>') {
            /* все посетители теперь относятся ко второй очереди */
            size_1 = 0;
            border = 0;
            continue;
        } else if (symbol == ']') {
            /* все посетители теперь относятся к первой очереди */
            size_1 = total;
            border = prev[0];
            continue;
        } else if (symbol == '<') {
            /* в первую очередь переходит половина посетителей */
            size_1 = total / 2;
            border = middle;
            continue;
        } else if (symbol == '[') {
            /* при нечетном количестве лишний остается в первой очереди */
            size_1 = (total + 1) / 2;
            border = total % 2 ? next[middle] : middle;
            continue;
        } else {
            continue;
        }

        /* перемещаем указатель середины на нужного соседа */
        int target_position = total / 2;
        if (middle_position < target_position) {
            middle = next[middle];
        } else if (middle_position > target_position) {
            middle = prev[middle];
        }
    }

    answer[answer_size++] = '\n';
    fwrite(answer, 1, (size_t)answer_size, stdout);

    free(prev);
    free(next);
    free(answer);
    return 0;
}
