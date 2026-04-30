def print_christmas_tree(n):
    num = 1
    row = 1
    while num <= n:
        items_in_row = min(row, n - num + 1)
        line = " ".join(str(num + i) for i in range(items_in_row))
        print(line.center(200))
        num += items_in_row
        row += 1

print_christmas_tree(1000)
